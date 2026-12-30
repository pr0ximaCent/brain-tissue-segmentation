"""Overlap with the reference labels."""

import torch

from .data import CLASSES


def dice(guess, truth):
    """[n, tissues], without "other". Not a number where the reference has none of that tissue."""
    out = []
    for k in range(1, len(CLASSES)):
        a, b = guess == k, truth == k
        size = b.sum((1, 2))
        d = 2 * (a & b).sum((1, 2)) / (a.sum((1, 2)) + size)
        out.append(torch.where(size > 0, d, torch.nan))
    return torch.stack(out, 1)
