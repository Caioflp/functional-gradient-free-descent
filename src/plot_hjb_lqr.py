from argparse import ArgumentParser
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from icecream import ic
from jaxtyping import Float, Array
from quadax import quadgk
from tqdm import tqdm

from prebases import (
    Prebasis,
    ConcreteBasis,
    Representation,
    MaternPrebasis
)

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_numpy_rank_promotion", "warn")

parser = ArgumentParser()
parser.add_argument("--results_dir")
parser.add_argument("--iterations", type=int, nargs="+")
parser.add_argument("-o", "--output", required=True)
args = parser.parse_args()

results_dir = Path(args.results_dir)

# Get problem data
with open(results_dir / "problem_data.json", "r") as file:
    problem_data = json.load(file)

# Get prebasis
with open(results_dir / "prebasis.json", "r") as file:
    prebasis = MaternPrebasis(**json.load(file))

# Get estimates and bases
estimates = []
bases = []
for i in args.iterations:
    # Get estimate and basis
    with open(results_dir / f"iterate{i:05}.json") as file:
        estimates.append(Representation(**json.load(file)))
    bases.append(ConcreteBasis(centers=prebasis.basis_centers[:len(estimates[-1])]))

# Build problem
T = problem_data["T"]
domain = jnp.array(problem_data["domain"])
plot_x_bar = problem_data["plot_x_bar"]
x_bar = problem_data["x_bar"]
dim = domain.shape[0]
space_dim = dim - 1
hardcoded_end = ic(problem_data["hardcoded_end"])
rescale_eq = ic(problem_data["rescale_eq"])
BIG_M = 10**5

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
    if rescale_eq:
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
    p = lambda t: 1 + jnp.sqrt(2) * jnp.tanh(jnp.sqrt(2) * (T - t))
    q = lambda t: T - t + jnp.log(jnp.cosh(jnp.sqrt(2)*(T - t)))
    t = t_x[0]
    x = t_x[1:]
    if rescale_eq:
        return p(t)*x@x/space_dim + q(t)
    else:
        return p(t)*x@x + space_dim*q(t)

res = 50
ticks_time = jnp.linspace(0, T, res)
ticks_space = jnp.linspace(-plot_x_bar, plot_x_bar, res)
t, x = jnp.meshgrid(ticks_time, ticks_space)
zeros = jnp.zeros((res, res, space_dim))
t_x = jnp.concat([t[..., None], zeros.at[:, :, 0].set(x)], axis=-1)
MAX_VAL = jnp.max(jax.vmap(jax.vmap(true_solution))(t_x))

# Build mosaic plot
plot_types = ["heatmap", "slices", "cost"]
mosaic = [[], [], []]
for row, plot_type in zip(mosaic, plot_types):
    for i in args.iterations:
        row.append(f"{plot_type}_iteration_{i}")
    row.append(f".")
    row.append(f"{plot_type}_solution")
    row.append(f".")
PLOT_SCALE = 0.8
fig, axs = plt.subplot_mosaic(
    mosaic,
    width_ratios=[1.0 for _ in args.iterations] + [0.15, 1.0, 0.1],
    height_ratios=[1.0, 1.0, 1.0],
    layout="constrained",
    figsize=(3*(1 + len(args.iterations)) * PLOT_SCALE, 9 * PLOT_SCALE),
)

def make_heatmap_plot(
    ax: mpl.axes.Axes,
    func: Callable[[Float[Array, "dim"]], Float[Array, ""]],
    title: str,
):
    resolution = 100
    ticks_time = jnp.linspace(0, T, resolution)
    ticks_space = jnp.linspace(-plot_x_bar, plot_x_bar, resolution)
    t, x = jnp.meshgrid(ticks_time, ticks_space)
    zeros = jnp.zeros((resolution, resolution, space_dim))

    # Evaluate the function across the whole grid
    t_x = jnp.concat([t[..., None], zeros.at[:, :, 0].set(x)], axis=-1)
    z = jax.vmap(jax.vmap(func))(t_x)

    imshow = ax.imshow(
        z,
        extent=[0.0, T, -plot_x_bar, plot_x_bar],
        origin="lower",
        cmap="magma",
        vmax=MAX_VAL,
        vmin=0,
        aspect="auto",
    )
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x_1$")
    ax.set_title(title)
    ax.set_box_aspect(1)

    return imshow

def make_slices_plot(
    ax: mpl.axes.Axes,
    func: Callable[[Float[Array, "dim"]], Float[Array, ""]],
):
    resolution = 100
    ones = jnp.ones((resolution, 1))
    n_slices = 3
    cmap = plt.get_cmap("magma")
    colors = [cmap(val) for val in [0.2, 0.5, 0.8]]
    times = [0.0, 0.5, 1.0]
    txs_plot = jnp.concatenate([
            jnp.concatenate([time*ones, jnp.linspace(-plot_x_bar, plot_x_bar, resolution).reshape(-1, 1), jnp.zeros((resolution, space_dim - 1))], axis=1) for time in times
        ], axis=0,
    )
    slices = txs_plot.reshape(n_slices, -1, dim)

    for slice, color in zip(slices, colors):
        ax.set_ylim(-0.1, MAX_VAL)
        ax.plot(
            slice[:, 1],
            jax.vmap(func)(slice),
            color=color,
        )
    ax.set_xlabel("$x_1$")
    ax.set_aspect("auto")
    ax.set_box_aspect(1)

def make_control_cost_plot(
    ax: mpl.axes.Axes,
    func: Callable[[Float[Array, "dim"]], Float[Array, ""]],
    n_paths: int = 100,
    dt: float = 1e-2,
    key: jax.random.PRNGKey = jax.random.key(42),
    color: str = "skyblue",
):
    n_steps = int(T / dt)

    if rescale_eq:
        feedback_control = lambda t_x: - space_dim * 0.5 * jax.grad(func)(t_x)[1:]
    else:
        feedback_control = lambda t_x: - 0.5 * jax.grad(func)(t_x)[1:]

    start_point = 3*jnp.ones((n_paths, space_dim))

    state_paths = jnp.empty((n_paths, n_steps+1, space_dim)).at[:, 0, :].set(start_point)
    control_paths = jnp.empty((n_paths, n_steps+1, space_dim)) \
                            .at[:, 0, :] \
                            .set(jax.vmap(feedback_control)(jnp.hstack([jnp.zeros((n_paths, 1)), start_point])))

    ts = dt * jnp.arange(n_steps+1)
    brownian_increments = jnp.sqrt(dt) * jax.random.normal(key=key, shape=(n_paths, n_steps, space_dim))
    for i in tqdm(range(1, n_steps+1)):
        state_paths = state_paths.at[:, i, :].set(
            state_paths[:, i-1, :] + dt * (
                state_paths[:, i-1, :] + control_paths[:, i-1, :]
            )
            + brownian_increments[:, i-1, :]
        )
        control_paths = control_paths.at[:, i, :].set(
            jax.vmap(feedback_control)(jnp.hstack([ts[i]*jnp.ones((n_paths, 1)), state_paths[:, i, :]]))
        )

    state_squared_norms = jnp.sum(state_paths * state_paths, axis=-1)
    assert state_squared_norms.shape == (n_paths, n_steps+1)
    control_squared_norms = jnp.sum(control_paths * control_paths, axis=-1)
    assert control_squared_norms.shape == (n_paths, n_steps+1)
    cost_integrals = dt * jnp.sum(state_squared_norms + control_squared_norms, axis=-1)
    final_costs = state_squared_norms[:, -1]
    costs = cost_integrals + final_costs

    if rescale_eq:
        costs /= space_dim

    assert costs.shape == (n_paths,)

    average_cost = jnp.mean(costs)


    # RANGE = 0.0, 1e9
    RANGE = 12, 60

    ax.hist(costs, range=RANGE, bins=30, color=color, alpha=0.4)
    ax.hist(costs, range=RANGE, bins=30, edgecolor=color, histtype="step", alpha=0.6)
    ax.set_xlabel("Cost")
    ax.set_xlim(*RANGE)
    ax.set_ylim(0, 185)
    ax.set_yticks([])
    ax.set_aspect("auto")
    ax.set_box_aspect(1)

# Heatmap plots
## Plot solution
heatmap_solution = make_heatmap_plot(axs["heatmap_solution"], true_solution, "Solution")
## Plot estimates
for index, (estimate, basis, i) in enumerate(zip(estimates, bases, args.iterations)):
    if hardcoded_end:
        func = lambda t_x: (T - t_x[0])*estimate.eval(t_x, basis=basis, prebasis=prebasis) + true_solution(t_x.at[0].set(T))
    else:
        func = estimate
    make_heatmap_plot(axs[f"heatmap_iteration_{i}"], func, title=f"Iteration #{i}")

    if index > 0:
        axs[f"heatmap_iteration_{i}"].set_ylabel(None)
        axs[f"heatmap_iteration_{i}"].yaxis.set_ticklabels([])

# Slices plots
## Plot solution
make_slices_plot(axs["slices_solution"], true_solution)
## Plot estimates
for index, (estimate, basis, i) in enumerate(zip(estimates, bases, args.iterations)):
    if hardcoded_end:
        func = lambda t_x: (T - t_x[0])*estimate.eval(t_x, basis=basis, prebasis=prebasis) + true_solution(t_x.at[0].set(T))
    else:
        func = estimate
    make_slices_plot(axs[f"slices_iteration_{i}"], func)

    if index > 0:
        axs[f"slices_iteration_{i}"].set_ylabel(None)
        axs[f"slices_iteration_{i}"].yaxis.set_ticklabels([])

# Cost plots
## Plot solution
TRUESOL_COLOR = "#000000"
# ESTIMATE_COLOR = "#4363d8"
ESTIMATE_COLOR = "#f58231"
print("Making control cost plots...")
make_control_cost_plot(axs["cost_solution"], true_solution, n_paths=1000, dt=1e-2, color=TRUESOL_COLOR)
## Plot estimates
for estimate, basis, i in zip(estimates, bases, args.iterations):
    if hardcoded_end:
        func = lambda t_x: (T - t_x[0])*estimate.eval(t_x, basis=basis, prebasis=prebasis) + true_solution(t_x.at[0].set(T))
    else:
        func = estimate
    make_control_cost_plot(axs[f"cost_iteration_{i}"], true_solution, n_paths=1000, dt=1e-2, color=TRUESOL_COLOR)
    make_control_cost_plot(axs[f"cost_iteration_{i}"], func, n_paths=1000, dt=1e-2, color=ESTIMATE_COLOR)


fig.savefig(args.output, dpi=300)
