"""The statistical method: an atlas, a brightness model per tissue, and expectation-maximisation (EM).

For each new scan the method repeats two steps:
  1. guess the tissue of every pixel from its brightness, its place in the brain and its neighbours
  2. re-estimate the brightness of every tissue, and the slow shading of the scanner, from that guess
Nothing about brightness is learned from the training scans. They are only used for the atlas.
"""

import torch
import torch.nn.functional as F

from .data import CLASSES

K = len(CLASSES)


def blur(x, sigma):
    """Gaussian blur of [n, c, H, W]."""
    r = max(1, int(3 * sigma + 0.5))
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    g = (g / g.sum()).repeat(x.shape[1], 1, 1)
    x = F.conv2d(x, g[:, :, :, None].reshape(-1, 1, 2 * r + 1, 1), padding=(r, 0), groups=x.shape[1])
    return F.conv2d(x, g.reshape(-1, 1, 1, 2 * r + 1), padding=(0, r), groups=x.shape[1])


def build_atlas(images, labels, sigma=1.5, floor=0.01):
    """How often each tissue occurs at each place: [K, H, W], summing to 1."""
    brain = (images > 0).float()[:, None]
    counts = (F.one_hot(labels, K).movedim(-1, 1).float() * brain).sum(0, keepdim=True)
    share = blur(counts, sigma) + floor
    return (share / share.sum(1, keepdim=True))[0]


def _shapes(h, w, like):
    """Smooth patterns that can describe scanner shading: flat, two slopes and three curves."""
    y = torch.linspace(-1, 1, h, device=like.device, dtype=like.dtype)[:, None].expand(h, w)
    x = torch.linspace(-1, 1, w, device=like.device, dtype=like.dtype)[None].expand(h, w)
    return torch.stack([torch.ones_like(x), x, y, x * y, x**2, y**2])


def segment(images, atlas, neighbours=0.5, shading=True, steps=30):
    """images [n, H, W] -> labels [n, H, W], tissue probabilities [n, K, H, W], shading [n, H, W]."""
    n, h, w = images.shape
    x, brain = images[:, None], (images > 0).float()[:, None]
    prior = atlas[None].expand(n, -1, -1, -1)
    chance = prior * brain
    patterns = _shapes(h, w, images)
    field = torch.ones_like(x)
    kernel = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], device=x.device, dtype=x.dtype).repeat(K, 1, 1, 1)
    for step in range(steps):
        flat = x / field
        weight = chance.sum((2, 3), keepdim=True) + 1e-6
        mean = (chance * flat).sum((2, 3), keepdim=True) / weight
        var = (chance * (flat - mean) ** 2).sum((2, 3), keepdim=True) / weight + 1e-4
        around = F.conv2d(chance, kernel, padding=1, groups=K)
        score = prior.log() - 0.5 * var.log() - 0.5 * (flat - mean) ** 2 / var + neighbours * around
        chance = score.softmax(1) * brain
        if shading and step >= 3:
            # Least squares: which mix of patterns turns the expected image into the observed one?
            certainty = (chance / var).sum(1)
            expected = (chance * mean / var).sum(1) / certainty.clamp(min=1e-6)
            a = (patterns[None] * expected[:, None]).flatten(2)
            wa = a * certainty.flatten(1)[:, None]
            left = wa @ a.mT + 1e-3 * certainty.sum((1, 2))[:, None, None] * torch.eye(6, device=x.device) * 1e-3
            right = (wa * x.flatten(2)).sum(2)
            mix = torch.linalg.solve(left, right)
            field = (mix[:, :, None, None] * patterns[None]).sum(1, keepdim=True).clamp(0.3, 3)
            field = field / ((field * brain).sum((2, 3), keepdim=True) / brain.sum((2, 3), keepdim=True))
    return chance.argmax(1) * brain[:, 0].long(), chance, field[:, 0]


def atlas_only(images, atlas):
    """The most common tissue at each place, without looking at the scan."""
    return atlas.argmax(0)[None] * (images > 0)
