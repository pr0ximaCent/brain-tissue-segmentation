import torch

from tissue.data import CLASSES, split_subjects
from tissue.em import atlas_only, build_atlas, segment
from tissue.metrics import dice
from tissue.network import UNet, change_scanner, fit, move, predict, prepare
from tissue.scanners import SCANNERS

BRIGHTNESS = torch.tensor([0.12, 0.24, 0.29, 0.38, 0.06])


def brains(n=6, seed=0, noise=0.015):
    """Made-up brains: nested ovals of slightly different size, so the right answer is known."""
    g = torch.Generator().manual_seed(seed)
    r = torch.linspace(-1, 1, 96)[:, None] ** 2 + torch.linspace(-1, 1, 80)[None] ** 2
    r = r.sqrt()[None] * (1 + 0.12 * (torch.rand(n, 1, 1, generator=g) - 0.5))
    y = torch.zeros(n, 96, 80, dtype=torch.long)
    for edge, k in ((0.8, 1), (0.62, 3), (0.35, 2), (0.18, 4)):
        y[r < edge] = k
    x = (BRIGHTNESS[y] + noise * torch.randn(y.shape, generator=g)).clamp(min=1e-3) * (r < 0.92)
    return x, y


def test_two_scans_of_one_person_stay_together():
    names = [f"OASIS_OAS1_{i:04d}_MR{j}" for i in range(50) for j in (1, 2)]
    s = split_subjects(names)
    people = [{n[:15] for n in part} for part in s.values()]
    assert sum(map(len, s.values())) == 100
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])


def test_atlas_adds_up_to_one():
    a = build_atlas(*brains())
    assert a.shape == (len(CLASSES), 96, 80) and torch.allclose(a.sum(0), torch.ones(96, 80))


def test_em_beats_the_atlas_and_finds_the_shading():
    atlas = build_atlas(*brains())
    x, y = brains(seed=1)
    slope = torch.linspace(0.75, 1.25, 80)[None, None]
    found, chance, field = segment(x * slope, atlas)
    assert dice(found, y).mean() > 0.95 > dice(atlas_only(x, atlas), y).mean()
    inside = y[0] > 0
    assert torch.corrcoef(torch.stack([field[0][inside], slope.expand_as(field)[0][inside]]))[0, 1] > 0.98
    flat, _, _ = segment(x * slope, atlas, shading=False)
    assert dice(flat, y).mean() < dice(found, y).mean()


def test_em_does_not_care_about_overall_brightness():
    atlas = build_atlas(*brains())
    x, _ = brains(seed=1)
    assert (segment(x, atlas)[0] != segment(x * 1.5, atlas)[0]).float().mean() < 0.01


def test_nothing_is_found_outside_the_brain():
    x, y = brains()
    atlas = build_atlas(x, y)
    outside = x == 0
    for g in (segment(x, atlas)[0], atlas_only(x, atlas), predict(UNet(), x)):
        assert g[outside].sum() == 0


def test_dice_known_values():
    truth = torch.zeros(1, 4, 4, dtype=torch.long)
    truth[0, :2] = 1
    guess = torch.zeros_like(truth)
    guess[0, 1:3] = 1
    d = dice(guess, truth)[0]
    assert d[0] == 0.5 and d[1:].isnan().all()


def test_moving_a_scan_moves_its_labels():
    _, y = brains()
    x2, y2 = move(BRIGHTNESS[y], y, torch.Generator().manual_seed(3))
    inside = x2 > 0
    assert ((x2 - BRIGHTNESS[y2]).abs() < 0.03)[inside].float().mean() > 0.9


def test_scanner_changes_keep_the_brain_outline():
    x, _ = brains()
    for f in (*SCANNERS.values(), lambda v: change_scanner(v, torch.Generator().manual_seed(0))):
        z = f(x)
        assert z.isfinite().all() and ((z > 0) == (x > 0)).float().mean() > 0.999


def test_network_learns_and_input_is_standardised():
    x, y = brains()
    z = prepare(x)[:, 0]
    assert abs(z[0][x[0] > 0].mean()) < 1e-4 and abs(z[0][x[0] > 0].std() - 1) < 1e-2
    net = fit(x, y, steps=40, batch=4, lr=5e-3, device="cpu")
    assert dice(predict(net, x), y).mean() > 0.8
