"""Draw the README images: the cover and the method diagram.

    python assets/make_images.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parents[1]))
from tissue.data import CLASSES, load_splits
from tissue.em import build_atlas
from tissue.figures import TISSUES

HERE = Path(__file__).parent
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        box = FancyBboxPatch((i, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4)
        ax.add_patch(box)
        ax.text(i + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(i + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            arrow = {"arrowstyle": "-|>", "color": INK, "lw": 1.4}
            ax.annotate("", (i + 0.985, 0.5), (i + 0.815, 0.5), arrowprops=arrow)
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cover():
    """One real slice, its reference labels, the atlas, and why brightness alone is not enough."""
    split = load_splits()
    x, y = split["train"]
    atlas = build_atlas(x, y)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    axes[0].imshow(x[4], cmap="gray", vmax=0.5)
    axes[1].imshow(y[4], cmap=TISSUES, vmin=0, vmax=4, interpolation="nearest")
    axes[2].imshow(atlas[3], cmap="gray", vmin=0, vmax=1)
    for ax, title in zip(axes, ("Brain slice", "Reference labels", "Atlas: chance of white matter")):
        ax.set_title(title, fontsize=12)
        ax.set(ylim=(185, 25), xlim=(5, 155))
        ax.axis("off")
    for k in range(1, 5):
        values = x[(y == k) & (x > 0)].numpy()
        axes[3].hist(values, bins=np.linspace(0, 0.55, 80), density=True, histtype="stepfilled", alpha=0.6,
                     color=TISSUES(k) if k != 3 else "#9b9789", label=CLASSES[k].capitalize())  # fmt: skip
    axes[3].set_title("Brightness of each tissue", fontsize=12)
    axes[3].set(yticks=[], xlabel="Brightness")
    axes[3].spines[["top", "right", "left"]].set_visible(False)
    axes[3].legend(frameon=False, fontsize=9)
    fig.savefig(HERE / "cover.png", dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover()
    flow(
        HERE / "method.png",
        [
            ("Brain slices", "414 people,\nsplit by person"),
            ("Label budget", "1, 3, 10, 30,\n100 or 290\nlabelled scans"),
            ("Two ideas", "atlas + statistics,\nor a U-Net"),
            ("Four scanners", "same, other\ncontrast, shading,\nnoise"),
            ("Compare", "overlap on 83\nunseen people"),
        ],
        "Both methods get exactly the same labelled scans. Everything is repeated with three random choices.",
    )
