"""Draw the figures and the summary table from results/scores.csv.

    python -m tissue.figures
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap

from .data import CLASSES, load_splits
from .em import atlas_only, build_atlas, segment
from .metrics import dice
from .network import UNet, predict
from .scanners import SCANNERS

matplotlib.use("Agg")
NAMES = {"atlas": "Atlas only", "em": "Statistical model", "unet": "U-Net",
         "unet_scanner": "U-Net, varied scanners"}  # fmt: skip
COLOURS = {"atlas": "#8a8a84", "em": "#b3541e", "unet": "#2a6fbb", "unet_scanner": "#1b7f5c"}
TISSUES = ListedColormap(["#000000", "#6c9bd2", "#e0a83c", "#f1ede4", "#c8553d"])


def draw_curve(path, t):
    """One panel per scanner: overlap against the number of labelled scans."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharey=True)
    for ax, scanner in zip(axes, SCANNERS):
        for m in NAMES:
            # First the mean over test scans, then the mean and range over the three random choices.
            g = t[(t.scanner == scanner) & (t.method == m)].groupby(["scans", "seed"])["mean"].mean().unstack()
            ax.plot(g.index, g.mean(axis=1), color=COLOURS[m], lw=2, marker="o", ms=5, label=NAMES[m])
            ax.fill_between(g.index, g.min(axis=1), g.max(axis=1), color=COLOURS[m], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(sorted(t.scans.unique()), sorted(t.scans.unique()))
        ax.minorticks_off()
        ax.set_title(scanner.capitalize(), fontsize=11)
        ax.set_xlabel("Labelled training scans")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
    axes[0].set_ylabel("Mean Dice")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_examples(path, results, split, size, scanner):
    """The median test scan of the statistical model, on a normal and on a changed scan."""
    x, y = split["train"]
    tx, ty = split["test"]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:size]
    atlas = build_atlas(x[order], y[order])
    states = torch.load(Path(results) / f"nets_{size}.pt", map_location="cpu", weights_only=True)
    nets = {k: UNet() for k in states}
    for k, n in nets.items():
        n.load_state_dict(states[k])
        n.eval()
    score = dice(segment(tx, atlas)[0], ty).nanmean(1)
    i = int(score.argsort()[len(score) // 2])
    fig, axes = plt.subplots(2, 6, figsize=(13, 5.9))
    for row, name in zip(axes, ("same scanner", scanner)):
        seen = SCANNERS[name](tx)[i : i + 1]
        guess = {"atlas": atlas_only(seen, atlas), "em": segment(seen, atlas)[0]}
        guess |= {k: predict(n, seen) for k, n in nets.items()}
        row[0].imshow(seen[0], cmap="gray")
        row[0].set_ylabel(name.capitalize(), fontsize=11)
        for ax, (title, g) in zip(row[1:], [("Reference", ty[i : i + 1]), *((NAMES[m], guess[m]) for m in NAMES)]):
            ax.imshow(g[0], cmap=TISSUES, vmin=0, vmax=4, interpolation="nearest")
            lines = [title] if name == "same scanner" else []
            if title != "Reference":
                lines.append(f"Dice {dice(g, ty[i : i + 1]).nanmean():.2f}")
            ax.set_title("\n".join(lines), fontsize=10)
    axes[0, 0].set_title("Scan", fontsize=10)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[], ylim=(185, 25), xlim=(5, 155))
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=TISSUES(k), ec="#777777") for k in range(1, 5)],
               [c.capitalize() for c in CLASSES[1:]], ncol=4, loc="lower center", frameon=False)  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--size", type=int, default=30, help="labelled scans used for the example figure")
    p.add_argument("--scanner", default="coil shading", choices=list(SCANNERS))
    a = p.parse_args()
    out = Path(a.out)
    t = pd.read_csv(out / "scores.csv")
    per_run = t.groupby(["scanner", "scans", "method", "seed"], sort=False)[["mean", *CLASSES[1:]]].mean()
    summary = per_run.groupby(level=[0, 1, 2], sort=False).mean()
    summary.to_csv(out / "summary.csv", float_format="%.4f")
    print(summary["mean"].unstack().round(3).to_string())
    # Paired comparison on the same test scans, averaged over the random choices of training scans. The interval only
    # covers the test scans, so the number of choices in which the network was better is printed next to it.
    for scanner in SCANNERS:
        for size in sorted(t.scans.unique()):
            here = t[(t.scanner == scanner) & (t.scans == size)]
            q = here.groupby(["method", "slice"])["mean"].mean().unstack(0)
            c = here.groupby(["method", "seed"])["mean"].mean().unstack(0)
            d = (q["unet_scanner"] - q["em"]).to_numpy()
            boot = np.random.default_rng(0).choice(d, (4000, len(d))).mean(1)
            low, high = np.percentile(boot, [2.5, 97.5])
            print(f"{scanner:14s} {size:4d} scans  varied U-Net minus statistical {d.mean():+.3f} "
                  f"({low:+.3f} to {high:+.3f}), better in {(c.unet_scanner > c.em).sum()} of {len(c)} choices")  # fmt: skip
    draw_curve(out / "curve.png", t)
    draw_examples(out / "examples.png", out, load_splits(a.data), a.size, a.scanner)


if __name__ == "__main__":
    main()
