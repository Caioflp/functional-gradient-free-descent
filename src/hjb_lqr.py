import re
import time
import sys
from argparse import ArgumentParser
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, List, Literal

import jax
import jax.numpy as jnp
from quadax import quadgk
import json
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
from icecream import ic
from jaxtyping import Float, Array

from src.optimizer import optimize
from src.prebases import (
    Prebasis,
    ConcreteBasis,
    Representation,
    MaternPrebasis,
    build_averaged_representation
)
from src.quasi_random import roberts_sequence
from src.random_dimension import (
    PoissonKDistribution,
    PowerOfTwo,
    MultipleOfN
)
from src.serialization import DEFAULT_CALLBACKS, get_last


ic.configureOutput(includeContext=True)

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_debug_nans", True)
jax.config.parse_flags_with_absl()


parser = ArgumentParser()
parser.add_argument("--use_cpu", action="store_true")
# === Domain data ===
parser.add_argument("--space_dim", type=int, default=1)
parser.add_argument("--T", type=float, default=5)
parser.add_argument("--x_bar", type=float, default=5)
# === Equation / inner product data ===
parser.add_argument("--hardcoded_end", action="store_true")
parser.add_argument("--rescale_eq", action="store_true")
parser.add_argument("--rescale_ip", action="store_true")
# === Our method data ===
parser.add_argument("--K_mean", type=int, default=128)
parser.add_argument("--K_multiple_of", type=int, default=None)
parser.add_argument("--sample_size_divisor", type=int, default=2)
parser.add_argument("--sample_size_domain", type=int, default=16*1024)
parser.add_argument("--sample_size_end", type=int, default=4*1024)
parser.add_argument("--prebasis_scaling_factor", type=float, default=15.0)
parser.add_argument("--precision", type=float, default=0.1)
parser.add_argument("--n_epochs", type=int, default=3_000)
parser.add_argument("--lr", type=float, default=0.1)
parser.add_argument("--start_from", default=None)
# === Run data ===
parser.add_argument("--results_dir")
parser.add_argument("--plot_period", type=int, default=100)
parser.add_argument("--plot_x_bar", type=float, default=3)
parser.add_argument("--iterate_callback_period", type=int, default=100)
parser.add_argument("--loss_callback_period", type=int, default=1)

args = parser.parse_args()

if args.use_cpu:
    jax.config.update("jax_platform_name", "cpu")

start_dir = Path(args.start_from) if args.start_from is not None else None

if start_dir is None:
    space_dim = args.space_dim
    dim = space_dim + 1
    T = args.T
    X_BAR = args.x_bar
    PLOT_X_BAR = args.plot_x_bar
    domain = jnp.array(
        [[0.0, T]] + [[-X_BAR, X_BAR] for _ in range(space_dim)]
    )
    PRECISION = args.precision
    K_MEAN = args.K_mean
    K_MULTIPLE_OF = args.K_multiple_of
    MAX_K = int(jnp.pow(2, 2 + jnp.ceil(jnp.log(K_MEAN) / jnp.log(2))))
    print(f"K_MEAN = {K_MEAN}, MAX_K = {MAX_K}")
    SAMPLE_SIZE_DIVISOR = args.sample_size_divisor
    PREBASIS_SCALING_FACTOR = args.prebasis_scaling_factor
    LR = args.lr
    SAMPLE_SIZE_DOMAIN = args.sample_size_domain
    SAMPLE_SIZE_END = args.sample_size_end
    HARDCODED_END = args.hardcoded_end
    RESCALE_EQ = args.rescale_eq
    RESCALE_IP = args.rescale_ip
else:
    print(f"Loading parameters from {args.start_from}...")
    with open(start_dir / "problem_data.json", "r") as file:
        problem_data = json.load(file)
    dim = problem_data["dim"]
    space_dim = dim - 1
    T = problem_data["T"]
    X_BAR = problem_data["x_bar"]
    PLOT_X_BAR = problem_data["plot_x_bar"]
    domain = jnp.array(problem_data["domain"])
    PRECISION = problem_data["precision"]
    K_MEAN = problem_data["K_mean"]
    K_MULTIPLE_OF = problem_data["K_multiple_of"]
    MAX_K = problem_data["max_K"]
    SAMPLE_SIZE_DIVISOR = problem_data["sample_size_divisor"]
    PREBASIS_SCALING_FACTOR = problem_data["prebasis_scaling_factor"]
    LR = problem_data["lr"]
    HARDCODED_END = problem_data["hardcoded_end"]
    try:
        RESCALE_EQ = problem_data["rescale_eq"]
    except KeyError:
        RESCALE_EQ = False
    try:
        RESCALE_IP = problem_data["rescale_ip"]
    except KeyError:
        RESCALE_IP = False
    print("Parameters loaded.")
    print("Loading last estimate...")
    start_estimate_params, start_epoch = get_last("iterate", dir=start_dir)
    start_estimate = Representation(**start_estimate_params)
    print("Last estimate loaded.")

N_EPOCHS = args.n_epochs
BIG_M = 10**5

# === Callbacks output directory ===
if args.results_dir is None:
    RESULTS_DIR = Path(
        f"results/hjb_lqr/{"hardcoded_end_" if HARDCODED_END else ""}{"rescale_eq_" if RESCALE_EQ else ""}{"rescale_ip_" if RESCALE_IP else ""}dim_{dim}_T_{T}_x_bar_{X_BAR}_k_mean_{K_MEAN}_{f"K_multiple_of_{K_MULTIPLE_OF}_" if K_MULTIPLE_OF is not None else ""}lr_{LR}_precision_{PRECISION}_prebasis_scaling_factor_{PREBASIS_SCALING_FACTOR}_c_{SAMPLE_SIZE_DIVISOR}"
    )
else:
    RESULTS_DIR = Path(args.results_dir)

RESULTS_DIR.mkdir(exist_ok=True, parents=True)
print("Results dir: ", RESULTS_DIR)


def sigma(sqr_norm: Float[Array, ""]) -> Float[Array, ""]:
    conditions = jnp.array([sqr_norm <= BIG_M**2, sqr_norm > BIG_M])
    nonzero_jit = jax.jit(jnp.nonzero, static_argnames="size")
    active_condition_idx = nonzero_jit(conditions, size=2)[0][0]
    functions = [lambda t: t, lambda t: BIG_M**2 + 2*BIG_M*jnp.sqrt(t)]
    return jax.lax.switch(active_condition_idx, functions, sqr_norm)

def H(
    x: Float[Array, "space_dim"],
    p: Float[Array, "space_dim"],
    M: Float[Array, "space_dim space_dim"],
) -> Float[Array, ""]:
    if RESCALE_EQ:
        return x@x / space_dim + x@p - 1/4 * space_dim * sigma(p@p) + 1/2 * jnp.trace(M)
    else:
        return x@x + x@p - 1/4 * sigma(p@p) + 1/2 * jnp.trace(M)


def L(
    u: Callable[[Float[Array, "dim"]], Float[Array, ""]],
) -> Callable[[Float[Array, "dim"]], Float[Array, ""]]:
    grad_u = jax.grad(u)
    hess_u = jax.hessian(u)
    return lambda t_x: grad_u(t_x)[0] + H(t_x[1:], grad_u(t_x)[1:], hess_u(t_x)[1:, 1:])


@jax.jit
def true_solution(t_x: Float[Array, "dim"]) -> Float[Array, ""]:
    # Following the paper's notation
    # p = lambda t: 1 + jnp.sqrt(2) * ((1 - jnp.exp(2*jnp.sqrt(2)*(t - T))) / (1 + jnp.exp(2*jnp.sqrt(2)*(t - T))))
    p = lambda t: 1 + jnp.sqrt(2) * jnp.tanh(jnp.sqrt(2) * (T - t))
    q = lambda t: T - t + jnp.log(jnp.cosh(jnp.sqrt(2)*(T - t)))
    # q = lambda t: quadgk(p, [t, T])[0]
    t = t_x[0]
    x = t_x[1:]
    if RESCALE_EQ:
        return p(t) * x@x / space_dim + q(t)
    else:
        return p(t) * x@x + space_dim * q(t)


def sample_end_time(n_samples: int, key: jax.random.PRNGKey):
    """Sample t_x points where t = T and x is distributed inside a space_dim dimensional cube

    Parameters
    ----------
    n_samples: int
        Number of samples to be drawn

    Returns
    -------
    t_x_end: Float[Array, "n_samples dim"]
        Array with sampled points from end time
    """
    t_x_end = jnp.column_stack(
        [
            domain[0, 1] * jnp.ones(n_samples),
            domain[1:, 0].T[None, :]
            + roberts_sequence(
                num_points=n_samples,
                dim=space_dim,
                perturb=True,
                key=key,
            ) @ jnp.diag((domain[1:, 1] - domain[1:, 0])),
        ]
    )
    return t_x_end

def sample_interior(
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

if start_dir is None:
    this_key, key = jax.random.split(jax.random.key(1))
    t_x_interior_loss = sample_interior(n_samples=SAMPLE_SIZE_DOMAIN, key=this_key)
    this_key, key = jax.random.split(key)
    t_x_end_loss = sample_end_time(n_samples=SAMPLE_SIZE_END, key=this_key)
    this_key, key = jax.random.split(jax.random.key(1))
    t_x_interior_inner_product = sample_interior(n_samples=SAMPLE_SIZE_DOMAIN, key=this_key)
else:
    t_x_interior_loss = jnp.array(problem_data["t_x_interior_loss"])
    t_x_end_loss = jnp.array(problem_data["t_x_end_loss"])
    t_x_interior_inner_product = jnp.array(problem_data["t_x_interior_inner_product"])
u_end = jax.vmap(true_solution)(t_x_end_loss)


def loss_functional(u):
    if HARDCODED_END:
        return jnp.mean(jax.vmap(L(lambda t_x: (T - t_x[0])*u(t_x) + true_solution(t_x.at[0].set(T))))(t_x_interior_loss)**2)
    else:
        return jnp.mean(jax.vmap(L(lambda t_x: u(t_x)))(t_x_interior_loss) ** 2) + jnp.mean(
            (jax.vmap(lambda t_x: u(t_x))(t_x_end_loss) - u_end) ** 2
        )

if start_dir is None:
    this_key, key = jax.random.split(key)
    t_x_interior_eval = sample_interior(n_samples=SAMPLE_SIZE_DOMAIN, key=this_key)
    this_key, key = jax.random.split(key)
    t_x_end_eval = sample_end_time(n_samples=SAMPLE_SIZE_END, key=this_key)
else:
    t_x_interior_eval = jnp.array(problem_data["t_x_interior_eval"])
    t_x_end_eval = jnp.array(problem_data["t_x_end_eval"])
u_end_eval = jax.vmap(true_solution)(t_x_end_eval)

def loss_functional_eval(u):
    if HARDCODED_END:
        return jnp.mean(jax.vmap(L(lambda t_x: (T - t_x[0])*u(t_x) + true_solution(t_x.at[0].set(T))))(t_x_interior_eval)**2)
    else:
        return jnp.mean(jax.vmap(L(u))(t_x_interior_eval) ** 2) + jnp.mean(
            (jax.vmap(u)(t_x_end_eval) - u_end_eval) ** 2
        )


def inner_product(u, v):
    L2_inner_product = jnp.mean(jax.vmap(lambda x: u(x) * v(x))(t_x_interior_inner_product))
    grad_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.grad(u)(x) * jax.grad(v)(x)))(t_x_interior_inner_product))
    hessian_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.hessian(u)(x) * jax.hessian(v)(x)))(t_x_interior_inner_product))
    if RESCALE_IP:
        return (L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product) / (1 + dim + dim**2)
    else:
        return L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product

def inner_product_eval(u, v):
    L2_inner_product = jnp.mean(jax.vmap(lambda x: u(x) * v(x))(t_x_interior_eval))
    grad_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.grad(u)(x) * jax.grad(v)(x)))(t_x_interior_eval))
    hessian_L2_inner_product = jnp.mean(jax.vmap(lambda x: jnp.sum(jax.hessian(u)(x) * jax.hessian(v)(x)))(t_x_interior_eval))
    if RESCALE_IP:
        return (L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product) / (1 + dim + dim**2)
    else:
        return L2_inner_product + grad_L2_inner_product + hessian_L2_inner_product

def heatmap_plot_callback(
    *,
    results_dir: Path,
    h: Representation,
    prebasis: Prebasis,
    basis: ConcreteBasis,
    epoch_num: int,
    plot_period: int,
    **kwargs,
):
    """Plot function for HJB equation

    Plots work by setting x_2 = x_3 = ... = x_n = 0 and making plots as a function of (t, x_1)
    """
    if (epoch_num % plot_period != 0) and (epoch_num != 1):
        return

    # 1. Create a grid over the full square [-pi, pi]
    resolution = 50
    ticks_time = jnp.linspace(0, T, resolution)
    ticks_space = jnp.linspace(-PLOT_X_BAR, PLOT_X_BAR, resolution)
    t, x = jnp.meshgrid(ticks_time, ticks_space)
    zeros = jnp.zeros((resolution, resolution, space_dim))

    # --- NEW MOSAIC LAYOUT LOGIC ---
    # Construct a layout string dynamically based on space_dim
    # Row i structure: estimate_i, solution_i, cbar_sol_i, diff_i, cbar_diff_i
    mosaic = []
    for i in range(space_dim):
        mosaic.append([f"est_{i}", f"sol_{i}", f"cbar_sol_{i}", f"diff_{i}", f"cbar_diff_{i}", f"rel_diff_{i}", f"cbar_rel_diff_{i}"])

    # Initialize mosaic layout with exact width ratios
    # Images get full width (1), colorbars get small specific width (0.05)
    fig, axd = plt.subplot_mosaic(
        mosaic,
        width_ratios=[1, 1, 0.05, 1, 0.05, 1, 0.05],
        figsize=(18, space_dim * 4),
        layout="constrained",  # Constrained layout works perfectly now
    )
    # --------------------------------

    for i in range(space_dim):
        # Fetch the pre-constructed axes out of the mosaic dictionary
        ax_estimate = axd[f"est_{i}"]
        ax_solution = axd[f"sol_{i}"]
        ax_diff = axd[f"diff_{i}"]
        ax_rel_diff = axd[f"rel_diff_{i}"]

        cax_solution = axd[f"cbar_sol_{i}"]
        cax_diff = axd[f"cbar_diff_{i}"]
        cax_rel_diff = axd[f"cbar_rel_diff_{i}"]

        # Force the image frames to remain square bounding boxes
        ax_estimate.set_box_aspect(1)
        ax_solution.set_box_aspect(1)
        ax_diff.set_box_aspect(1)
        ax_rel_diff.set_box_aspect(1)

        # 2. Evaluate the function across the whole grid
        if HARDCODED_END:
            estimate = lambda t_x: (T - t_x[0]) * h.eval(t_x, basis=basis, prebasis=prebasis) + true_solution(t_x.at[0].set(T))
        else:
            estimate = lambda t_x: h.eval(t_x, basis=basis, prebasis=prebasis)
        current_slice_domain = jnp.concat([t[..., None], zeros.at[:, :, i].set(x)], axis=-1)
        z_estimate = jax.vmap(jax.vmap(estimate))(current_slice_domain)
        z_solution = jax.vmap(jax.vmap(true_solution))(current_slice_domain)

        z_min = z_solution.min()
        z_max = z_solution.max()

        # 4. Plot using imshow
        ax_estimate.set_title(f"Estimate")
        ax_solution.set_title("Solution")
        ax_diff.set_title("Absolute difference")
        ax_rel_diff.set_title("Relative difference (capped at 100%)")

        im_estimate = ax_estimate.imshow(
            z_estimate,
            extent=[0, T, -PLOT_X_BAR, PLOT_X_BAR],
            origin="lower",
            cmap="magma",
            aspect="auto",
            vmin=z_min,
            vmax=z_max,
        )
        im_solution = ax_solution.imshow(
            z_solution,
            extent=[0, T, -PLOT_X_BAR, PLOT_X_BAR],
            origin="lower",
            cmap="magma",
            aspect="auto",
            vmin=z_min,
            vmax=z_max,
        )
        im_diff = ax_diff.imshow(
            jnp.abs(z_solution - z_estimate),
            extent=[0, T, -PLOT_X_BAR, PLOT_X_BAR],
            origin="lower",
            cmap="magma",
            aspect="auto",
        )
        im_rel_diff = ax_rel_diff.imshow(
            jnp.minimum(jnp.abs(z_solution - z_estimate) / (z_solution + 1E-32), 1),
            extent=[0, T, -PLOT_X_BAR, PLOT_X_BAR],
            origin="lower",
            cmap="magma",
            aspect="auto",
            norm=colors.LogNorm(
                vmax=1,
                vmin=1e-3,
            ),
        )

        # Draw the color bars directly into their pre-arranged structural layout slots
        fig.colorbar(im_solution, cax=cax_solution, label="u(x, y)")
        fig.colorbar(im_diff, cax=cax_diff, label="|h(x, y) - u(x, y)|")
        cbar = fig.colorbar(im_rel_diff, cax=cax_rel_diff, label="100*|h(x, y) - u(x, y)| / u(x, y)")
        cbar.ax.set_ylim(1e-3, 1)
        cbar.ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=5))
        cbar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: f'{x*100:g}%'))

        ax_solution.set_xlabel("$t$")
        ax_estimate.set_xlabel("$t$")
        ax_diff.set_xlabel("$t$")
        ax_solution.set_ylabel(f"$x_{i+1}$")
        ax_estimate.set_ylabel(f"$x_{i+1}$")
        ax_diff.set_ylabel(f"$x_{i+1}$")

    fig.suptitle(f"Estimate and Solution - HJB equation multiple slices")

    fig.savefig(results_dir / f"heatmap{epoch_num:05}.png", dpi=200)
    plt.close()

def panic_stop_callback(
    loss: float,
    **kwargs,
):
    if loss > 1e30:
        sys.exit(1)

def plot_callback(
    *,
    results_dir: Path,
    h: Representation,
    prebasis: Prebasis,
    basis: ConcreteBasis,
    epoch_num: int,
    plot_period: int,
    **kwargs,
):
    """Plot function for HJB equation

    Plots work by setting x_2 = x_3 = ... = x_n = 0 and making plots as a function of (t, x_1)
    """
    if (epoch_num % plot_period != 0) and (epoch_num != 1):
        return

    ones = jnp.ones((100, 1))
    n_slices = 3 * 3
    relative_time_step = 1 / (n_slices - 1)
    xs_plot = jnp.concatenate(
        [
            jnp.concatenate(
                [
                    ones
                    * (
                        domain[0][0]
                        + j * relative_time_step * (domain[0][1] - domain[0][0])
                    ),  # time
                    jnp.linspace(-PLOT_X_BAR, PLOT_X_BAR, 100).reshape(-1, 1),  # x_1
                    jnp.zeros((100, space_dim - 1)),  # x_2, ..., x_n
                ],
                axis=1,
            )
            for j in range(n_slices)
        ],
        axis=0,
    )
    slices = xs_plot.reshape(n_slices, -1, dim)

    fig, axs = plt.subplots(nrows=n_slices // 3, ncols=3, figsize=(12, 10))
    axs = axs.flatten()
    if HARDCODED_END:
        estimate = (
            lambda t_x: (T - t_x[0])*h.eval(t_x, basis=basis, prebasis=prebasis)
                        + true_solution(t_x.at[0].set(T))
        )
    else:
        estimate = lambda t_x: h.eval(t_x, basis=basis, prebasis=prebasis)
    for j, slice in enumerate(slices):
        axs[j].set_ylim(-0.5, jnp.max(jax.vmap(true_solution)(slice)))
        axs[j].plot(
            slice[:, 1],
            jax.vmap(true_solution)(slice),
            color="black",
            label="true solution",
        )
        axs[j].plot(
            slice[:, 1],
            jax.vmap(estimate)(slice),
            label="h_hat",
            color="blue",
        )
        axs[j].plot(
            slice[:, 1],
            jnp.abs(
                jax.vmap(L(estimate))(slice)
            ),
            label="|L[h_hat]|",
            color="orange",
            linestyle="--",
        )
        axs[j].plot(
            slice[:, 1],
            jnp.abs(jax.vmap(L(lambda x: true_solution(x)))(slice)),
            label="|L[h_star]|",
            color="black",
            linestyle="--",
        )
        axs[j].set_title(f"t = {j}/{n_slices-1}*{T}")
        axs[j].legend(loc="best")
    fig.tight_layout()
    fig.savefig(results_dir / f"estimate{epoch_num:05}.png", dpi=200)
    plt.close()


def plot_averaged_estimator_callback(
    *,
    results_dir: Path,
    epoch_num: int,
    basis: ConcreteBasis,
    prebasis: Prebasis,
    optimization_path: List[Representation] = None,
    end: bool = False,
    **kwargs,
):
    if not end:
        return
    ones = jnp.ones((100, 1))
    n_slices = 3 * 3
    relative_time_step = 1 / (n_slices - 1)
    xs_plot = jnp.concatenate(
        [
            jnp.concatenate(
                [
                    ones
                    * (
                        domain[0][0]
                        + j * relative_time_step * (domain[0][1] - domain[0][0])
                    ),  # time
                    jnp.linspace(domain[1][0], domain[1][1], 100).reshape(-1, 1),  # x_1
                    jnp.zeros((100, space_dim - 1)),  # x_2, ..., x_n
                ],
                axis=1,
            )
            for j in range(n_slices)
        ],
        axis=0,
    )
    slices = xs_plot.reshape(n_slices, -1, dim)

    fig, axs = plt.subplots(nrows=n_slices // 3, ncols=3, figsize=(12, 10))
    axs = axs.flatten()
    average = build_averaged_representation(optimization_path, max_K=len(optimization_path[-1]))
    if HARDCODED_END:
        estimate = (
            lambda t_x: (T - t_x[0])*average.eval(t_x, basis=basis, prebasis=prebasis)
                        + true_solution(t_x.at[0].set(T))
        )
    else:
        estimate = lambda t_x: average.eval(t_x, basis=basis, prebasis=prebasis)
    for j, slice in enumerate(slices):
        axs[j].set_ylim(-0.5, jnp.max(jax.vmap(true_solution)(slice)))
        axs[j].plot(
            slice[:, 1],
            jax.vmap(true_solution)(slice),
            color="black",
            label="true solution",
        )
        axs[j].plot(
            slice[:, 1],
            jax.vmap(estimate)(slice),
            label="h_hat",
            color="blue",
        )
        axs[j].plot(
            slice[:, 1],
            jnp.abs(
                jax.vmap(L(estimate))(slice)
            ),
            label="|L[h_hat]|",
            color="orange",
            linestyle="--",
        )
        axs[j].plot(
            slice[:, 1],
            jnp.abs(jax.vmap(L(lambda x: true_solution(x)))(slice)),
            label="|L[h_star]|",
            color="black",
            linestyle="--",
        )
        axs[j].set_title(f"t = {j}/{n_slices-1}*{T}")
        axs[j].legend(loc="best")
    fig.tight_layout()
    fig.savefig(results_dir / f"averaged_estimate_after_{epoch_num}_epochs.png", dpi=200)
    plt.close()


def save_problem_data_callback(epoch_num:int, **kwargs):
    if epoch_num != 0:
        return
    with open(RESULTS_DIR / "problem_data.json", "w") as file:
        json.dump(
            dict(
                hardcoded_end=HARDCODED_END,
                rescale_eq=RESCALE_EQ,
                rescale_ip=RESCALE_IP,
                T=T,
                x_bar=X_BAR,
                plot_x_bar=PLOT_X_BAR,
                dim=dim,
                domain=domain.tolist(),
                precision=PRECISION,
                K_mean=K_MEAN,
                max_K=MAX_K,
                sample_size_divisor=SAMPLE_SIZE_DIVISOR,
                prebasis_scaling_factor=PREBASIS_SCALING_FACTOR,
                lr=LR,
                t_x_end_loss=t_x_end_loss.tolist(),
                t_x_interior_loss=t_x_interior_loss.tolist(),
                t_x_interior_inner_product=t_x_interior_inner_product.tolist(),
                t_x_end_eval=t_x_end_eval.tolist(),
                t_x_interior_eval=t_x_interior_eval.tolist(),
            ),
        file)


def plot_pinn_callback(model, params, epoch_num, **kwargs):
    if epoch_num % 300 != 0:
        return
    ones = jnp.ones((100, 1))
    n_slices = 3 * 3
    relative_time_step = 1 / (n_slices - 1)
    xs_plot = jnp.concatenate(
        [
            jnp.concatenate(
                [
                    ones
                    * (
                        domain[0][0]
                        + j * relative_time_step * (domain[0][1] - domain[0][0])
                    ),  # time
                    jnp.linspace(domain[1][0], domain[1][1], 100).reshape(-1, 1),  # x_1
                    jnp.zeros((100, space_dim - 1)),  # x_2, ..., x_n
                ],
                axis=1,
            )
            for j in range(n_slices)
        ],
        axis=0,
    )
    slices = xs_plot.reshape(n_slices, -1, dim)

    fig, axs = plt.subplots(nrows=n_slices // 3, ncols=3, figsize=(12, 10))
    axs = axs.flatten()
    estimate = lambda t_x: model.apply(params, t_x)
    for j, slice in enumerate(slices):
        axs[j].set_ylim(-0.5, jnp.max(jax.vmap(true_solution)(slice)))
        axs[j].plot(
            slice[:, 1],
            jax.vmap(true_solution)(slice),
            color="black",
            label="true solution",
        )
        axs[j].plot(
            slice[:, 1],
            jax.vmap(estimate)(slice),
            label="h_hat",
            color="blue",
        )
        axs[j].plot(
            slice[:, 1],
            jnp.abs(
                jax.vmap(L(estimate))(slice)
            ),
            label="|L[h_hat]|",
            color="orange",
            linestyle="--",
        )
        axs[j].plot(
            slice[:, 1],
            jnp.abs(jax.vmap(L(lambda x: true_solution(x)))(slice)),
            label="|L[h_star]|",
            color="black",
            linestyle="--",
        )
        axs[j].set_title(f"t = {j}/{n_slices-1}*{T}")
        axs[j].legend(loc="best")
    fig.tight_layout()
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    fig.savefig(RESULTS_DIR / f"pinn_{epoch_num}_epochs_{n_params}_parameters", dpi=200)
    plt.close()


if __name__ == "__main__":
    start = time.time()
    prebasis = MaternPrebasis(precision=PRECISION)
    prebasis.sample_centers(
        sample_interior,
        n_samples=MAX_K,
        key=jax.random.PRNGKey(42),
        scaling_factor=PREBASIS_SCALING_FACTOR,
        barycenter=domain.T.mean(axis=0)
    )
    poisson = PoissonKDistribution(k_mean=K_MEAN)
    optimize(
        loss_functional=loss_functional,
        loss_functional_eval=loss_functional_eval,
        inner_product=inner_product,
        inner_product_eval=inner_product_eval,
        prebasis=prebasis,
        preconditioner=lambda t, K: t[K],
        n_fsgd_steps=N_EPOCHS,
        learning_rate_schedule=lambda _: LR,
        k_distribution=PowerOfTwo(poisson) if K_MULTIPLE_OF is None else MultipleOfN(poisson, N=K_MULTIPLE_OF),
        sample_size_divisor=SAMPLE_SIZE_DIVISOR,
        rng=jax.random.key(0),
        callbacks=DEFAULT_CALLBACKS + [panic_stop_callback, plot_callback, heatmap_plot_callback, save_problem_data_callback, plot_averaged_estimator_callback],
        results_dir=RESULTS_DIR,
        # true_solution=(lambda t_x: (true_solution(t_x) - true_solution(t_x.at[0].set(T))) / (T - t_x[0])) if HARDCODED_END else lambda t_x: true_solution(t_x),  # uses a lot of memory
        plot_period=args.plot_period,
        iterate_callback_period=args.iterate_callback_period,
        loss_callback_period=args.loss_callback_period,
        start_estimate=None if start_dir is None else start_estimate,
        start_epoch=None if start_dir is None else start_epoch,
    )
    end = time.time()
    print(f"took {end - start} seconds")
