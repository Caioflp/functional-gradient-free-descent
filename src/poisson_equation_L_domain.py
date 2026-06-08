import time
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib.animation import FuncAnimation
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


parser = ArgumentParser()
# === Our method data ===
parser.add_argument("--K_mean", type=int, default=128)
parser.add_argument("--sample_size_divisor", type=int, default=2)
parser.add_argument("--sample_size_domain", type=int, default=16*1024)
parser.add_argument("--sample_size_boundary", type=int, default=4*1024)
parser.add_argument("--prebasis_scaling_factor", type=float, default=2.0)
parser.add_argument("--precision", type=float, default=0.1)
parser.add_argument("--n_epochs", type=int, default=3_000)
parser.add_argument("--lr", type=float, default=0.1)
# === Run data ===
parser.add_argument("--results_dir")
parser.add_argument("--plot_period", type=int, default=50)
parser.add_argument("--iterate_callback_period", type=int, default=50)
parser.add_argument("--loss_callback_period", type=int, default=1)

args = parser.parse_args()

# === Domain data ===
dim = 2
# The domain is L-shaped
#
#  pi |---------------------|
#     |                     |
#     |                     |
#     |                     |
#  0  |          |----------|
#     |          |
#     |          |
#     |          |
# -pi |----------|
#    -pi         0          pi
n_segments = 8 # each segments has length pi

# === Prebasis data ===
PRECISION = args.precision

# === Our method data ===
K_MEAN = args.K_mean
MAX_K = int(jnp.pow(2, 1 + jnp.ceil( jnp.log(K_MEAN) / jnp.log(2) )))
print(f"K_MEAN = {K_MEAN}, MAX_K = {MAX_K}")
SAMPLE_SIZE_DIVISOR = args.sample_size_divisor
PREBASIS_SCALING_FACTOR = args.prebasis_scaling_factor
LR = args.lr
N_EPOCHS = args.n_epochs

# === Callbacks output directory ===
if args.results_dir is None:
    RESULTS_DIR = Path(
        f"results/poisson_L/lr_{LR}_K_MEAN_{K_MEAN}_square_true_prebasis_scaling_factor_{PREBASIS_SCALING_FACTOR}_precision{PRECISION}"
    )
else:
    RESULTS_DIR = Path(args.results_dir)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
print(RESULTS_DIR)


def true_solution(x: Float[Array, "dim"]) -> Float[Array, ""]:
    return jnp.sin(x[0])*jnp.sin(x[1])

L = lambda u: lambda x: jnp.trace(jax.hessian(u)(x)) - jnp.trace(jax.hessian(true_solution)(x))

def sample_boundary(n_points_per_line_segment: int):
    """Sample x points from the boundary of L-shaped region

    Samples uniformly spaced points for one line segment and replicates it, scaling and translating,
    for each part of the boundary


    Parameters
    ----------
    n_points_per_line_segment: int
        Number of points to be sampled from each pi-long line segment

    Returns
    -------
    x_boundary: Float[Array, "n_points_per_line_segment*n_segments 2"]
        Array with sampled points from boundary.
    """


    linspace = jnp.linspace(start=0.0, stop=1.0, num=n_points_per_line_segment)[:, None]
    interpolators = jnp.hstack([linspace, 1-linspace]) # n_points x 2
    vertices = [
        [-jnp.pi, -jnp.pi],
        [-jnp.pi, 0.0],
        [-jnp.pi, jnp.pi],
        [0.0, jnp.pi],
        [jnp.pi, jnp.pi],
        [jnp.pi, 0.0],
        [0.0, 0.0],
        [0.0, -jnp.pi],
    ]
    segments = jnp.array([[vertices[i], vertices[(i+1)%n_segments]] for i in range(n_segments)]) # n_segments x 2 x 2
    x_boundary = jnp.einsum("ij,kjl->kil", interpolators, segments) # n_segments x n_points x 2
    return x_boundary.reshape(-1, 2) # (n_segments * n_points) x 2


def sample_domain(
        n_samples_per_square: int,
        key: jax.random.PRNGKey,
    ):
    """Sample x points from the whole domain, stratifying by the 3 pi x pi squares

    Parameters
    ----------
    n_samples_per_square: int
        Number of samples to be drawn from each of the 3 pi x pi squares
    key: jax.random.PRNGKey
        Key for `roberts_sequence` perturbation
    anchor: Float[Array, "dim"]
        Point around which to scale samples.
    scale_factor: float
        Scale factor to be applied to all points.
        This is intended to be used when sampling centers for basis functions,
        to improve solution around domain border.

    Returns
    -------
    x: Float[Array, "n_samples dim"]
        Array with sampled points from domain
    """
    roberts_samples = roberts_sequence(
        num_points=n_samples_per_square,
        dim=dim,
        perturb=True,
        key=key,
    )[None, :, :]

    corners = jnp.array([
        [-jnp.pi, -jnp.pi],
        [-jnp.pi, 0.0],
        [0.0, 0.0]
    ])[:, None, :]
    x = (corners + jnp.pi * roberts_samples).reshape(-1, 2)
    # intercalate between points in each square
    x = x.reshape(3, -1, 2).transpose(1, 0, 2).reshape(-1, 2)

    return x


def sample_prebasis_centers(
        n_samples: int,
        key: jax.random.PRNGKey,
        scaling_factor: float = None,
        square: bool = False,
        anchor: Float[Array, "dim"] = None,
    ):
    """Sample x points from the whole domain, stratifying by the 3 pi x pi squares

    Parameters
    ----------
    n_samples_per_square: int
        Number of samples to be drawn from each of the 3 pi x pi squares
    key: jax.random.PRNGKey
        Key for `roberts_sequence` perturbation
    anchor: Float[Array, "dim"]
        Point around which to scale samples.
    scale_factor: float
        Scale factor to be applied to all points.
        This is intended to be used when sampling centers for basis functions,
        to improve solution around domain border.

    Returns
    -------
    x: Float[Array, "n_samples dim"]
        Array with sampled points from domain
    """

    if square:
        roberts_samples = roberts_sequence(
            num_points=n_samples,
            dim=dim,
            perturb=True,
            key=key,
        )
        x = jnp.array([-jnp.pi, -jnp.pi]) + 2*jnp.pi*roberts_samples
    else:
        roberts_samples = roberts_sequence(
            num_points=n_samples // 3,
            dim=dim,
            perturb=True,
            key=key,
        )[None, :, :]
        corners = jnp.array([
            [-jnp.pi, -jnp.pi],
            [-jnp.pi, 0.0],
            [0.0, 0.0]
        ])[:, None, :]
        x = (corners + jnp.pi * roberts_samples).reshape(-1, 2)
        # intercalate between points in each square
        x = x.reshape(3, -1, 2).transpose(1, 0, 2).reshape(-1, 2)
    if scaling_factor is None:
        return x
    if anchor is None:
        anchor = jnp.mean(x, axis=0, keepdims=True)
    x = anchor + scaling_factor * (x - anchor)

    return x

n_interior_points = args.sample_size_domain
n_boundary_points = args.sample_size_boundary

this_key, key = jax.random.split(jax.random.key(42))
x_interior_loss = sample_domain(n_interior_points // 3, this_key)
x_boundary_loss = sample_boundary(n_boundary_points // n_segments)
u_boundary_loss = jax.vmap(true_solution)(x_boundary_loss)

this_key, key = jax.random.split(key)
x_interior_eval = sample_domain(n_interior_points // 3, this_key)
x_boundary_eval = sample_boundary(n_boundary_points // n_segments)
u_boundary_eval = jax.vmap(true_solution)(x_boundary_eval)

def loss_functional(u):
    return jnp.mean(jax.vmap(L(u))(x_interior_loss) ** 2) + jnp.mean((jax.vmap(u)(x_boundary_loss) - u_boundary_loss) ** 2)
def loss_functional_eval(u):
    return jnp.mean(jax.vmap(L(u))(x_interior_eval) ** 2) + jnp.mean((jax.vmap(u)(x_boundary_eval) - u_boundary_eval) ** 2)


def inner_product(u, v):
    L2_inner_product = jnp.mean(jax.vmap(lambda x: u(x) * v(x))(x_interior_loss))
    grad_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.grad(u)(x) * jax.grad(v)(x)))(x_interior_loss))
    hessian_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.hessian(u)(x) * jax.hessian(v)(x)))(x_interior_loss))
    return L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product
def inner_product_eval(u, v):
    L2_inner_product = jnp.mean(jax.vmap(lambda x: u(x) * v(x))(x_interior_eval))
    grad_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.grad(u)(x) * jax.grad(v)(x)))(x_interior_eval))
    hessian_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.hessian(u)(x) * jax.hessian(v)(x)))(x_interior_eval))
    return L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product

def save_problem_data_callback(epoch_num:int, **kwargs):
    if epoch_num != 0:
        return
    with open(RESULTS_DIR / "problem_data.json", "w") as file:
        json.dump(
            dict(
                dim=dim,
                precision=PRECISION,
                K_mean=K_MEAN,
                max_K=MAX_K,
                sample_size_divisor=SAMPLE_SIZE_DIVISOR,
                lr=LR,
                x_interior_loss=x_interior_loss.tolist(),
                x_boundary_loss=x_boundary_loss.tolist(),
                x_interior_eval=x_interior_eval.tolist(),
                x_boundary_eval=x_boundary_eval.tolist(),
            ),
        file)

def plot_callback(
    *,
    h: Representation,
    prebasis: Prebasis,
    basis: ConcreteBasis,
    epoch_num: int,
    results_dir: Path,
    plot_callback_period: int,
    **kwargs,
):
    """Plot function for Poisson eigenvalue equation"""

    if (epoch_num % plot_callback_period != 0) and (epoch_num != 1):
        return

    # 1. Create a grid over the full square [-pi, pi]
    ticks = jnp.linspace(-jnp.pi, jnp.pi, 500)
    x, y = jnp.meshgrid(ticks, ticks)

    # 2. Evaluate the function across the whole grid
    # (Assuming func is vectorized or written in JAX)
    z_estimate = jax.vmap(jax.vmap(lambda x: h.eval(x, basis=basis, prebasis=prebasis)))(jnp.concat([x[..., None], y[..., None]], axis=-1))
    z_solution = jax.vmap(jax.vmap(true_solution))(jnp.concat([x[..., None], y[..., None]], axis=-1))

    # 3. Define the Mask for the "missing" quadrant
    # The excluded region is [0, pi] x [-pi, pi]
    # (The right half of the square)
    mask = (x > 0) & (y < 0)

    # Apply the mask by setting excluded values to NaN
    z_estimate_masked = jnp.where(mask, jnp.nan, z_estimate)
    z_solution_masked = jnp.where(mask, jnp.nan, z_solution)

    # 4. Plot using imshow
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))
    ax_estimate, ax_solution, ax_diff = axs
    ax_estimate.set_title(f"Estimate")
    ax_solution.set_title("Solution")
    ax_diff.set_title("Absolute difference")
    ax_estimate.imshow(
        z_estimate_masked,
        extent=[-jnp.pi, jnp.pi, -jnp.pi, jnp.pi],
        origin="lower",
        cmap="magma",
        vmin=-1.1,
        vmax=1.1,
    )
    im_solution = ax_solution.imshow(
        z_solution_masked,
        extent=[-jnp.pi, jnp.pi, -jnp.pi, jnp.pi],
        origin="lower",
        cmap="magma",
        vmin=-1.1,
        vmax=1.1,
    )
    im_diff = ax_diff.imshow(
        jnp.abs(z_solution_masked - z_estimate_masked),
        extent=[-jnp.pi, jnp.pi, -jnp.pi, jnp.pi],
        origin="lower",
        cmap="magma"
    )

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.colorbar(im_solution, ax=axs.ravel()[:-1].tolist(), label="u(x, y)", shrink=0.6)
    fig.colorbar(im_diff, ax=axs[-1], label="|h(x, y) - u(x, y)|", shrink=0.6)
    fig.suptitle(f"Estimate and Solution - Poisson equation on L-shaped Domain \n Epoch {epoch_num}")

    # fig.tight_layout()
    fig.savefig(results_dir / f"estimate{epoch_num:05}.png", dpi=200)
    plt.close()

if __name__ == "__main__":
    start = time.time()
    prebasis = MaternPrebasis(precision=PRECISION)
    prebasis.sample_centers(
        sample_prebasis_centers,
        n_samples=MAX_K,
        key=jax.random.key(0),
        scaling_factor=PREBASIS_SCALING_FACTOR,
        anchor=jnp.array([0.0, 0.0]),
        square=True,
    )
    optimize(
        loss_functional=loss_functional,
        loss_functional_eval=loss_functional_eval,
        inner_product=inner_product,
        inner_product_eval=inner_product_eval,
        true_solution=true_solution,
        prebasis=prebasis,
        preconditioner=lambda t, K: t[K],
        n_fsgd_steps=N_EPOCHS,
        learning_rate_schedule=lambda _: LR,
        k_distribution=PowerOfTwo(PoissonKDistribution(k_mean=K_MEAN)),
        sample_size_divisor=SAMPLE_SIZE_DIVISOR,
        rng=jax.random.key(0),
        results_dir=RESULTS_DIR,
        callbacks=DEFAULT_CALLBACKS + [plot_callback, save_problem_data_callback],
        loss_callback_period=args.loss_callback_period,
        iterate_callback_period=args.iterate_callback_period,
        plot_callback_period=args.plot_period,
        start_estimate=None,
        start_epoch=None,
    )
    end = time.time()
    print(f"took {end - start} seconds")
