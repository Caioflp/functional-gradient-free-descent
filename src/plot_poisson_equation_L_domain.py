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
def true_solution(x: Float[Array, "dim"]) -> Float[Array, ""]:
    return jnp.sin(x[0])*jnp.sin(x[1])
L = lambda u: lambda x: jnp.trace(jax.hessian(u)(x)) - jnp.trace(jax.hessian(true_solution)(x))

# Build mosaic plot
PLOT_SCALE = 4/5
mosaic = [[]]
for row in mosaic:
    for i in args.iterations:
        row.append(f"heatmap_iteration_{i}")
    row.append(f".")
    row.append(f"heatmap_solution")
mosaic[0] = mosaic[0]
fig, axs = plt.subplot_mosaic(
    mosaic,
    width_ratios=[1.0 for _ in args.iterations] + [0.15, 1.0],
    layout="constrained",
    figsize=(PLOT_SCALE * 3*(1 + len(args.iterations)), PLOT_SCALE * 3.2),
)

def make_heatmap_plot(
    ax: mpl.axes.Axes,
    func: Callable[[Float[Array, "dim"]], Float[Array, ""]],
    title: str,
):
    # 1. Create a grid over the full square [-pi, pi]
    ticks = jnp.linspace(-jnp.pi, jnp.pi, 500)
    x, y = jnp.meshgrid(ticks, ticks)

    # 2. Evaluate the function across the whole grid
    # (Assuming func is vectorized or written in JAX)
    z = jax.vmap(jax.vmap(func))(jnp.concat([x[..., None], y[..., None]], axis=-1))

    # 3. Define the Mask for the "missing" quadrant
    # The excluded region is [0, pi] x [-pi, pi]
    # (The right half of the square)
    mask = (x > 0) & (y < 0)

    # Apply the mask by setting excluded values to NaN
    z_masked = jnp.where(mask, jnp.nan, z)

    imshow = ax.imshow(
        z_masked,
        extent=[-jnp.pi, jnp.pi, -jnp.pi, jnp.pi],
        origin="lower",
        cmap="magma",
        vmax=1,
        vmin=-1,
        aspect="auto",
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(title)
    ax.set_box_aspect(1)

    return imshow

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

fig.savefig(args.output, dpi=300, bbox_inches="tight")
