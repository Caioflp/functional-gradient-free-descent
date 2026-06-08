from argparse import ArgumentParser
import json
from glob import glob

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from tqdm import tqdm
from icecream import ic


parser = ArgumentParser()
parser.add_argument("--results_dirs", nargs="+")
parser.add_argument("--labels", nargs="+")
parser.add_argument("--linestyles", nargs="+")
parser.add_argument("--include_distance", action="store_true")
parser.add_argument("--no_fill", action="store_true")
parser.add_argument("--loss_ylim", type=float, nargs=2)
parser.add_argument("--distance_ylim", type=float, nargs=2)
parser.add_argument("--logx", action="store_true")
parser.add_argument("-o", "--output", required=True)
args = parser.parse_args()

if args.labels is None:
    labels = [None for _ in args.results_dirs]
else:
    labels = args.labels

assert len(args.results_dirs) == len(labels), "Provide as many labels as results directories"
if args.linestyles is not None:
    assert(len(args.linestyles) == len(args.labels))
else:
    args.linestyles = ["-" for _ in labels]

if len(args.results_dirs) == 1:
    colors = ["#000070"]
elif len(args.results_dirs) == 2:
    colors = ["#000070", "#d6415a"]
else:
    colors = list(mpl.color_sequences["tab20"])[:len(args.results_dirs)]


PLOT_SCALE = 4 / 5
if args.include_distance:
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(12 * PLOT_SCALE, 4.6 * PLOT_SCALE))
    ax_loss, ax_distance = axs
else:
    fig, ax_loss = plt.subplots(nrows=1, ncols=1, figsize=(10 * PLOT_SCALE, 10 * PLOT_SCALE))

ax_loss.set_xlabel("Iteration  $t$")
ax_loss.set_ylabel(r"Risk  $\mathcal{R}(t)$")
if args.include_distance:
    ax_distance.set_xlabel("Iteration  $t$")
    ax_distance.set_ylabel(r"Distance to solution  $\| h_t - h^{\star} \|_{\mathcal{H}}$")

data = {}
for results_dir in args.results_dirs:
    data[results_dir] = {}
    for data_path in tqdm(sorted(glob(f"{results_dir}/loss*.json"))):
        epoch_num = int(
            data_path.split("/")[-1].removeprefix("loss").removesuffix(".json")
        )
        with open(data_path) as data_file:
            data[results_dir][epoch_num] = json.load(data_file)

for results_dir, label, color, linestyle in zip(args.results_dirs, labels, colors, args.linestyles):
    print(label)
    ic(results_dir)
    ic(color)
    ts = np.array(list(data[results_dir].keys())) + 1
    losses = [datum["loss"] for datum in data[results_dir].values()]
    if args.include_distance:
        distances = [datum["distance to solution"] for datum in data[results_dir].values()]

    ax_loss.plot(
        ts,
        losses,
        label=label,
        color=color,
        linewidth=1,
        linestyle=linestyle,
    )
    if args.labels is not None:
        ax_loss.legend(loc="upper right")
    if not args.no_fill:
        ax_loss.fill_between(ts, losses, 0, color=color, alpha=0.1)
    if args.include_distance:
        ax_distance.plot(
            ts,
            distances,
            label=label,
            color=color,
            linewidth=1,
            linestyle=linestyle,
        )
        if args.labels is not None:
            ax_distance.legend(loc="upper right")
        if not args.no_fill:
            ax_distance.fill_between(ts, distances, 0, color=color, alpha=0.1)

ax_loss.set_yscale("log")
ax_loss.margins(x=0, y=0)
if args.loss_ylim is not None:
    ax_loss.set_ylim(args.loss_ylim)
if args.include_distance:
    ax_distance.margins(x=0, y=0)
    ax_distance.set_yscale("log")
    if args.distance_ylim is not None:
        ax_distance.set_ylim(args.distance_ylim)

if args.logx:
    ax_loss.set_xscale("log")
    if args.include_distance:
        ax_distance.set_xscale("log")


fig.tight_layout(pad=4.0)
fig.savefig(args.output, bbox_inches="tight", dpi=200)
