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
from tqdm import tqdm

from prebases import (
    Prebasis,
    ConcreteBasis,
    Representation,
    MaternPrebasis
)

jax.config.update("jax_enable_x64", True)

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
space_dim = 1
dim = 1 + space_dim
domain = jnp.array([[0.0, problem_data["T"]], [0.0, 2 * jnp.pi]])  # 0 <= t <= T, 0 <= x <= 2*pi
L = lambda u: lambda x: jax.hessian(u)(x)[1, 1] - jax.grad(u)(x)[0]
true_solution = lambda x: jnp.exp(-x[0]) * jnp.sin(x[1])

# Build mosaic plot
mosaic = [[], []]
plot_types = ["heatmap", "slices"]
for row, plot_type in zip(mosaic, plot_types):
    for i in args.iterations:
        row.append(f"{plot_type}_iteration_{i}")
    row.append(f".")
    row.append(f"{plot_type}_solution")
mosaic[0] = mosaic[0] + ["."]
mosaic[1] = mosaic[1] + ["."]
PLOT_SCALE = 4/5
fig, axs = plt.subplot_mosaic(
    mosaic,
    width_ratios=[1.0 for _ in args.iterations] + [0.15, 1.0, 0.1],
    height_ratios=[1.0, 1.0],
    layout="constrained",
    figsize=(PLOT_SCALE * 3*(1 + len(args.iterations)), PLOT_SCALE * 6.2),
)

def make_heatmap_plot(
    ax: mpl.axes.Axes,
    func: Callable[[Float[Array, "dim"]], Float[Array, ""]],
    title: str,
):
    # Definitions for heatmap plots
    t_ticks = jnp.linspace(domain[0, 0], domain[0, 1], 100)
    x_ticks = jnp.linspace(domain[1, 0], domain[1, 1], 100)
    t, x = jnp.meshgrid(t_ticks, x_ticks)

    # Evaluate the function across the whole grid
    # (Assuming func is vectorized or written in JAX)
    z = jax.vmap(jax.vmap(func))(jnp.concat([t[..., None], x[..., None]], axis=-1))

    imshow = ax.imshow(
        z,
        extent=domain.ravel().tolist(),
        origin="lower",
        cmap="magma",
        vmax=1,
        vmin=-1,
        aspect="auto",
    )
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x$")
    ax.set_title(title)
    ax.set_box_aspect(1)

    return imshow

def make_slices_plot(
    ax: mpl.axes.Axes,
    func: Callable[[Float[Array, "dim"]], Float[Array, ""]],
):
    ones = jnp.ones((100, 1))
    n_slices = 3
    cmap = plt.get_cmap("magma")
    colors = [cmap(val) for val in [0.2, 0.5, 0.8]]
    relative_time_step = 1 / (n_slices - 1)
    times = [0.0, 1.0, 3.0]
    txs_plot = jnp.concatenate([
            jnp.concatenate([time*ones, jnp.linspace(0.0, 2*jnp.pi, 100).reshape(-1, 1), ], axis=1) for time in times
        ], axis=0,
    )
    slices = txs_plot.reshape(n_slices, -1, dim)

    for slice, color in zip(slices, colors):
        ax.set_ylim(-1.5, 1.5)
        ax.plot(
            slice[:, 1],
            jax.vmap(func)(slice),
            color=color,
        )
    ax.set_xlabel("$x$")
    ax.set_aspect("auto")
    ax.set_box_aspect(1)

# Heatmap plots
## Plot solution
heatmap_solution = make_heatmap_plot(axs["heatmap_solution"], true_solution, "Solution")
## Plot estimates
for index, (estimate, basis, i) in enumerate(zip(estimates, bases, args.iterations)):
    make_heatmap_plot(
        axs[f"heatmap_iteration_{i}"],
        lambda t_x: estimate.eval(t_x, basis=basis, prebasis=prebasis),
        title=f"Iteration #{i}"
    )

    if index > 0:
        axs[f"heatmap_iteration_{i}"].set_ylabel(None)
        axs[f"heatmap_iteration_{i}"].yaxis.set_ticklabels([])

# Slices plots
## Plot solution
make_slices_plot(axs["slices_solution"], true_solution)
## Plot estimates
for index, (estimate, basis, i) in enumerate(zip(estimates, bases, args.iterations)):
    make_slices_plot(
        axs[f"slices_iteration_{i}"],
        lambda t_x: estimate.eval(t_x, basis=basis, prebasis=prebasis),
    )

    if index > 0:
        axs[f"slices_iteration_{i}"].set_ylabel(None)
        axs[f"slices_iteration_{i}"].yaxis.set_ticklabels([])

fig.savefig(args.output, dpi=300)
