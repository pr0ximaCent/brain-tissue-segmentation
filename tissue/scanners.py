"""Test scans as another scanner might have produced them.

These changes are written separately from the random changes used in training, so the network never practises on
exactly these.
"""

import torch


def same(x):
    return x


def other_contrast(x):
    """Bright tissues move closer together, as with a different echo time."""
    top = x.amax((1, 2), keepdim=True)
    return x / (x + 0.35 * top) * 1.35 * top


def coil_shading(x):
    """The signal fades with distance from a receiver coil near one corner of the head."""
    n, h, w = x.shape
    rows = torch.arange(h, dtype=x.dtype)[:, None] / h
    cols = torch.arange(w, dtype=x.dtype)[None] / w
    distance = ((rows - 0.0) ** 2 + (cols - 0.1) ** 2).sqrt()
    gain = 1 / (0.6 + distance) ** 1.2
    return x * gain / gain.mean()


def noisy(x, level=0.04):
    """Noise as it appears in magnitude images (Rician)."""
    gen = torch.Generator().manual_seed(7)
    a, b = (torch.randn(x.shape, generator=gen) * level for _ in range(2))
    return ((x + a) ** 2 + b**2).sqrt() * (x > 0)


SCANNERS = {"same scanner": same, "other contrast": other_contrast, "coil shading": coil_shading, "noise": noisy}
