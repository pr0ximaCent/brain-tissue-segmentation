"""A small 2D U-Net and its training."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import CLASSES

K = len(CLASSES)


def block(a, b):
    layers = []
    for c in (a, b):
        layers += [nn.Conv2d(c, b, 3, padding=1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(0.1)]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, widths=(24, 48, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((1, *widths), widths))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.out = nn.Conv2d(widths[0], K, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for layer, s in zip(self.up, skips[-2::-1]):
            x = layer(torch.cat([F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False), s], 1))
        return self.out(x)


def prepare(images):
    """Zero mean and unit spread inside the brain of each scan."""
    x, brain = images[:, None], (images > 0)[:, None]
    n = brain.sum((2, 3), keepdim=True).clamp(min=1)
    mean = (x * brain).sum((2, 3), keepdim=True) / n
    sd = (((x - mean) ** 2 * brain).sum((2, 3), keepdim=True) / n).sqrt()
    return (x - mean) / sd.clamp(min=1e-6) * brain


def change_scanner(images, gen, strength=1.0):
    """Random contrast, shading and noise, different for every scan. The brain outline stays the same."""
    n, h, w = images.shape
    dev = images.device
    rand = lambda *s: (torch.rand(*s, generator=gen) * 2 - 1).to(dev)  # noqa: E731
    brain = images > 0
    top = images.amax((1, 2), keepdim=True)
    x = top * (images / top) ** torch.exp(strength * 0.5 * rand(n, 1, 1))
    coarse = torch.exp(strength * 0.35 * rand(n, 1, 3, 3))
    x = x * F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=True)[:, 0].clamp(0.3, 3)
    noise = torch.randn(n, h, w, generator=gen).to(dev) * (strength * 0.015 * (1 + rand(n, 1, 1)))
    return (x + noise).clamp(min=1e-4) * brain


def move(images, labels, gen):
    """Random small rotation, zoom and shift, and a left-right mirror half of the time."""
    n = len(images)
    rand = lambda s: ((torch.rand(n, generator=gen) * 2 - 1) * s).to(images.device)  # noqa: E731
    angle, zoom = rand(math.radians(10)), 1 + rand(0.1)
    mirror = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).to(images.device)
    h, w = images.shape[1:]
    cos, sin = zoom * angle.cos(), zoom * angle.sin()
    rows = [torch.stack([cos * mirror, -sin * h / w, rand(0.05)], 1), torch.stack([sin * mirror * w / h, cos, rand(0.05)], 1)]
    where = F.affine_grid(torch.stack(rows, 1), (n, 1, h, w), align_corners=False)
    x = F.grid_sample(images[:, None], where, align_corners=False)[:, 0]
    y = F.grid_sample(labels[:, None].float(), where, mode="nearest", align_corners=False)[:, 0].long()
    return x, y


def fit(images, labels, steps=800, batch=8, lr=2e-3, scanner=False, seed=0, device=None):
    """Same number of steps whatever the number of training scans. The last weights are used, nothing is picked."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    images, labels = images.to(device), labels.to(device)
    net = UNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    net.train()
    for _ in range(steps):
        i = torch.randint(len(images), (batch,), generator=gen).to(device)
        x, y = move(images[i], labels[i], gen)
        if scanner:
            x = change_scanner(x, gen)
        brain = x > 0
        logits = net(prepare(x))
        p, t = logits.softmax(1), F.one_hot(y, K).movedim(-1, 1).float()
        p, t = p * brain[:, None], t * brain[:, None]
        dice = 1 - (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
        loss = F.cross_entropy(logits.movedim(1, -1)[brain], y[brain]) + dice.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return net.eval()


@torch.no_grad()
def predict(net, images, batch=32):
    device = next(net.parameters()).device
    parts = [net(prepare(x.to(device))).argmax(1).cpu() for x in images.split(batch)]
    return torch.cat(parts) * (images > 0)
