from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import json
import matplotlib.pyplot as plt
import time
from icecream import ic
from jaxtyping import Float, Array

from src.optimizer import optimize
from src.prebases import (
    Prebasis,
    ConcreteBasis,
    Representation,
    MaternPrebasis,
)
from src.quasi_random import roberts_sequence
from src.random_dimension import (
    PoissonKDistribution,
    PowerOfTwo
)
from src.serialization import DEFAULT_CALLBACKS


jax.config.update("jax_enable_x64", True)
jax.config.update("jax_debug_nans", True)
jax.disable_jit()


parser = ArgumentParser()
# === Problem data
parser.add_argument("--T", type=float, default=5)
# === Our method data ===
parser.add_argument("--with_preconditioning", action="store_true")
parser.add_argument("--K_mean", type=int, default=64)
parser.add_argument("--sample_size_divisor", type=int, default=4)
parser.add_argument("--sample_size_interior", type=int, default=8*1024)
parser.add_argument("--sample_size_boundary", type=int, default=2*1024)
parser.add_argument("--sample_size_start", type=int, default=2*1024)
parser.add_argument("--prebasis_scaling_factor", type=float, default=2.0)
parser.add_argument("--precision", type=float, default=0.1)
parser.add_argument("--n_epochs", type=int, default=3_000)
parser.add_argument("--lr", type=float, default=0.2)
# === Run data ===
parser.add_argument("--results_dir")
parser.add_argument("--plot_period", type=int, default=50)
parser.add_argument("--iterate_callback_period", type=int, default=50)
parser.add_argument("--loss_callback_period", type=int, default=1)

args = parser.parse_args()

# === Domain data ===
space_dim = 1
dim = 1 + space_dim
T = args.T
domain = jnp.array([[0.0, T], [0.0, 2 * jnp.pi]])  # 0 <= t <= T, 0 <= x <= 2*pi

# === Our method data ===
K_MEAN = args.K_mean
MAX_K = int(jnp.pow(2, 1 + jnp.ceil( jnp.log(K_MEAN) / jnp.log(2) )))
print(f"K_MEAN = {K_MEAN}, MAX_K = {MAX_K}")
SAMPLE_SIZE_DIVISOR = args.sample_size_divisor
PRECISION = args.precision
LR = args.lr
PREBASIS_SCALING_FACTOR = args.prebasis_scaling_factor

# === Callbacks output directory ===
if args.results_dir is None:
    RESULTS_DIR = Path(
        f"results/heat/bar_lr_{LR}_K_MEAN_{K_MEAN}_precision{PRECISION}_prebasis_scaling_factor_{PREBASIS_SCALING_FACTOR}_T_{T}"
    )
else:
    RESULTS_DIR = Path(args.results_dir)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
print("Results dir: ", RESULTS_DIR)


L = lambda u: lambda x: jax.hessian(u)(x)[1, 1] - jax.grad(u)(x)[0]
true_solution = lambda x: jnp.exp(-x[0]) * jnp.sin(x[1])

def sample_spacetime_boundary(n_points_per_segment: int):
    """Sample evenly_spaced points where t in [0, T] and x is one of the two ends of the interval.

    Parameters
    ----------
    n_points_per_segment: int
        Number of points to be sampled from [0, T] x {x} for x = domain[1, 0] and x = domain[1, 1]

    Returns
    -------
    t_x_boundary: Float[Array, "n_spacetime_points_per_face*2 dim"]
        Array with sampled points from spacetime_boundary
    """

    linspace = jnp.linspace(start=0.0, stop=1.0, num=n_points_per_segment)
    left_end = jnp.column_stack([T * linspace[:, None], domain[1, 0]* jnp.ones((n_points_per_segment, 1))])
    right_end = jnp.column_stack([T * linspace[:, None], domain[1, 1]* jnp.ones((n_points_per_segment, 1))])
    t_x_boundary = jnp.vstack([left_end, right_end])
    return t_x_boundary

def sample_start_time(n_samples: int):
    """Sample t_x points where t = 0 and x is evenly spaced inside an interval

    Parameters
    ----------
    n_samples: int
        Number of samples to be drawn

    Returns
    -------
    t_x_start: Float[Array, "n_samples dim"]
        Array with sampled points from start time
    """
    x = domain[1, 0] + (domain[1, 1] - domain[1, 0]) * jnp.linspace(start=0.0, stop=1.0, num=n_samples)
    t_x_start = jnp.column_stack([jnp.zeros((n_samples, 1)), x[:, None]])
    return t_x_start

def sample_spacetime_domain(
    n_samples: int,
    key: jax.random.PRNGKey,
    scaling_factor: float = None,
    barycenter: Float[Array, "dim"] = None,
):
    """Sample t_x points from the whole spacetime domain

    Parameters
    ----------
    n_samples: int
        Number of samples to be drawn
    key: jax.random.PRNGKey
        Key for `roberts_sequence` perturbation

    Returns
    -------
    t_x: Float[Array, "n_samples dim"]
        Array with sampled points from spacetime domain
    """
    roberts_samples = roberts_sequence(
        num_points=n_samples,
        dim=dim,
        perturb=True,
        key=key,
    )
    t_x = domain[:, 0][None, :] + roberts_samples @ jnp.diag(domain[:, 1] - domain[:, 0])
    if scaling_factor is None:
        return t_x
    if barycenter is None:
        barycenter = jnp.mean(t_x, axis=0, keepdims=True)
    t_x = barycenter + scaling_factor * (t_x - barycenter)
    return t_x



# Algorithm
this_rng, key = jax.random.split(jax.random.key(0))
t_x_start_loss = sample_start_time(args.sample_size_start)
t_x_boundary_loss = sample_spacetime_boundary(args.sample_size_boundary)
t_x_domain_loss = sample_spacetime_domain(args.sample_size_interior, this_rng)
u_boundary_loss = jax.vmap(true_solution)(t_x_boundary_loss)
u_start_loss = jax.vmap(true_solution)(t_x_start_loss)

this_rng, key = jax.random.split(jax.random.key(0))
t_x_domain_inner_product = sample_spacetime_domain(args.sample_size_interior, this_rng)

# Eval
this_rng, key = jax.random.split(jax.random.key(0))
t_x_start_eval = sample_start_time(args.sample_size_start)
t_x_boundary_eval = sample_spacetime_boundary(args.sample_size_boundary)
t_x_domain_eval = sample_spacetime_domain(args.sample_size_interior, this_rng)
u_boundary_eval = jax.vmap(true_solution)(t_x_boundary_eval)
u_start_eval = jax.vmap(true_solution)(t_x_start_eval)




def loss_functional(u):
    return (
        jnp.mean(jax.vmap(L(u))(t_x_domain_loss)**2)
        + jnp.mean((jax.vmap(u)(t_x_boundary_loss) - u_boundary_loss)**2)
        + jnp.mean((jax.vmap(u)(t_x_start_loss) - u_start_loss)**2)
    )

def loss_functional_eval(u):
    return (
        jnp.mean(jax.vmap(L(u))(t_x_domain_eval)**2)
        + jnp.mean((jax.vmap(u)(t_x_boundary_eval) - u_boundary_eval)**2)
        + jnp.mean((jax.vmap(u)(t_x_start_eval) - u_start_eval)**2)
    )


def inner_product(u, v):
    L2_inner_product = jnp.mean(jax.vmap(lambda x: u(x) * v(x))(t_x_domain_inner_product))
    grad_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.grad(u)(x) * jax.grad(v)(x)))(t_x_domain_inner_product))
    hessian_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.hessian(u)(x) * jax.hessian(v)(x)))(t_x_domain_inner_product))
    return L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product

def inner_product_eval(u, v):
    L2_inner_product = jnp.mean(jax.vmap(lambda x: u(x) * v(x))(t_x_domain_eval))
    grad_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.grad(u)(x) * jax.grad(v)(x)))(t_x_domain_eval))
    hessian_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.hessian(u)(x) * jax.hessian(v)(x)))(t_x_domain_eval))
    return L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product



def save_problem_data_callback(epoch_num:int, **kwargs):
    if epoch_num != 0:
        return
    with open(RESULTS_DIR / "problem_data.json", "w") as file:
        json.dump(
            dict(
                dim=dim,
                T=T,
                precision=PRECISION,
                K_mean=K_MEAN,
                max_K=MAX_K,
                sample_size_divisor=SAMPLE_SIZE_DIVISOR,
                lr=LR,
                prebasis_scaling_factor=PREBASIS_SCALING_FACTOR,
                t_x_start_loss=t_x_start_loss.tolist(),
                t_x_boundary_loss=t_x_boundary_loss.tolist(),
                t_x_domain_loss=t_x_domain_loss.tolist(),
                t_x_start_eval=t_x_start_eval.tolist(),
                t_x_boundary_eval=t_x_boundary_eval.tolist(),
                t_x_domain_eval=t_x_domain_eval.tolist(),
            ),
        file)


def plot_callback(
    *,
    h: Representation,
    prebasis: Prebasis,
    basis: ConcreteBasis,
    epoch_num: int,
    plot_period: int,
    results_dir: Path,
    **kwargs,
):
    """Plot function for Heat equation on a bar"""

    if (epoch_num % plot_period != 0) and (epoch_num != 1):
        return

    t_ticks = jnp.linspace(domain[0, 0], domain[0, 1], 100)
    x_ticks = jnp.linspace(domain[1, 0], domain[1, 1], 100)
    t, x = jnp.meshgrid(t_ticks, x_ticks)

    # 2. Evaluate the function across the whole grid
    # (Assuming func is vectorized or written in JAX)
    z_estimate = jax.vmap(jax.vmap(lambda x: h.eval(x, basis=basis, prebasis=prebasis)))(jnp.concat([t[..., None], x[..., None]], axis=-1))
    z_solution = jax.vmap(jax.vmap(true_solution))(jnp.concat([t[..., None], x[..., None]], axis=-1))

    # 4. Plot using imshow
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))
    ax_estimate, ax_solution, ax_diff = axs
    ax_estimate.set_title("Estimate")
    ax_solution.set_title("Solution")
    ax_diff.set_title("Absolute difference")
    im_estimate = ax_estimate.imshow(
        z_estimate,
        extent=domain.ravel().tolist(),
        origin="lower",
        cmap="magma",
        vmax=1,
        vmin=-1,
    )
    im_solution = ax_solution.imshow(
        z_solution,
        extent=domain.ravel().tolist(),
        origin="lower",
        cmap="magma",
        vmax=1,
        vmin=-1,
    )
    im_diff = ax_diff.imshow(
        jnp.abs(z_solution - z_estimate),
        extent=domain.ravel().tolist(),
        origin="lower",
        cmap="magma"
    )

    for ax in axs:
        ax.set_xlabel("t")
        ax.set_ylabel("x")

    fig.colorbar(im_solution, ax=axs.ravel()[:-1].tolist(), label="u(t, x)", shrink=0.6)
    fig.colorbar(im_diff, ax=axs[-1], label="|h(t, x) - u(t, x)|", shrink=0.6)
    fig.suptitle(f"Estimate and Solution - Heat equation on bar \n Epoch {epoch_num}")

    # fig.tight_layout()
    fig.savefig(results_dir / f"estimate{epoch_num:05}.png", dpi=200)
    plt.close()

if __name__ == "__main__":
    start = time.time()
    prebasis = MaternPrebasis(precision=PRECISION)
    prebasis.sample_centers(
        sample_spacetime_domain,
        n_samples=MAX_K,
        key=jax.random.key(42),
        scaling_factor=PREBASIS_SCALING_FACTOR,
        barycenter=domain.T.mean(axis=0),
    )
    optimize(
        loss_functional=loss_functional,
        loss_functional_eval=loss_functional_eval,
        inner_product=inner_product,
        inner_product_eval=inner_product_eval,
        prebasis=prebasis,
        preconditioner=(lambda t, K: t[K]) if args.with_preconditioning else (lambda t, K: 1),
        n_fsgd_steps=args.n_epochs,
        learning_rate_schedule=lambda _: LR,
        k_distribution=PowerOfTwo(PoissonKDistribution(k_mean=K_MEAN)),
        sample_size_divisor=SAMPLE_SIZE_DIVISOR,
        rng=jax.random.key(0),
        results_dir=RESULTS_DIR,
        callbacks=DEFAULT_CALLBACKS + [save_problem_data_callback, plot_callback],
        true_solution=true_solution,
        plot_period=args.plot_period,
        iterate_callback_period=args.iterate_callback_period,
        loss_callback_period=args.loss_callback_period,
        start_estimate=None,
        start_epoch=None,
    )
    end = time.time()
    print(f"took {end - start} seconds")
