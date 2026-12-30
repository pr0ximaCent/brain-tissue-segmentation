"""Compare all methods for a growing number of labelled training scans, on normal and on changed test scans.

    python -m tissue.experiment
    python -m tissue.experiment --quick
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from .data import CLASSES, load_splits
from .em import atlas_only, build_atlas, segment
from .metrics import dice
from .network import fit, predict
from .scanners import SCANNERS

METHODS = ("atlas", "em", "unet", "unet_scanner")


def rows(guess, truth, **info):
    d = dice(guess, truth)
    return [{**info, "slice": i, **dict(zip(CLASSES[1:], r))} for i, r in enumerate(d.tolist())]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 10, 30, 100, 290])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="a few scans and steps, to check the setup")
    a = p.parse_args()
    if a.quick:
        a.sizes, a.seeds, a.steps = [2], 1, 10
    split = load_splits(a.data, limit=6 if a.quick else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, y = split["train"]
    tx, ty = split["test"]
    table = []
    for seed in range(a.seeds):
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
        for size in a.sizes:
            start = time.time()
            # Every method gets exactly the same labelled scans.
            pick = order[:size]
            atlas = build_atlas(x[pick], y[pick])
            nets = {
                "unet": fit(x[pick], y[pick], a.steps, seed=seed),
                "unet_scanner": fit(x[pick], y[pick], a.steps, scanner=True, seed=seed),
            }
            if seed == 0:
                torch.save({k: n.state_dict() for k, n in nets.items()}, out / f"nets_{size}.pt")
            for name, change in SCANNERS.items():
                seen = change(tx)
                guesses = {"atlas": atlas_only(seen, atlas), "em": segment(seen, atlas)[0]}
                guesses |= {k: predict(n, seen) for k, n in nets.items()}
                for method, g in guesses.items():
                    table += rows(g, ty, method=method, scans=size, seed=seed, scanner=name)
            t = pd.DataFrame(table)
            t["mean"] = t[list(CLASSES[1:])].mean(axis=1)
            t.to_csv(out / "scores.csv", index=False, float_format="%.4f")
            now = t[(t.scans == size) & (t.seed == seed)].pivot_table(index="method", columns="scanner", values="mean")
            print(f"seed {seed}, {size} labelled scans, {time.time() - start:.0f} s\n{now.round(3).to_string()}\n", flush=True)


if __name__ == "__main__":
    main()
