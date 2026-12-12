"""image.trunk=unet + image.cond=spade: the loop state (p_t, z_t) modulates the U-Net decoder (presentation_plan.md §8)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch

from predict import predict_tensor
from submission.config import apply_overrides, get_config
from submission.image import ImageUNet, pack_image, packed_channels
from submission.model import build_refiner
from tests.test_carry_tokens import C_X, TinyBase

MID = ["image.trunk=unet", "image.trunk_channels=16,32,48,64"]


def make(*overrides):
    cfg = apply_overrides(get_config("attempt11"), MID + list(overrides))
    torch.manual_seed(0)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


def inputs(cfg, H=64, W=64):
    torch.manual_seed(1)
    f = pack_image(torch.randn(1, C_X, H // 16, W // 16), torch.rand(1, 3, H, W), cfg.image.stride)
    return f, torch.randn(1, 1, H, W)


def edges(model, f, y, z):
    _, image = model.split_features(f)
    return model.image(image, y, z)


def perturb(model):
    for conv in model.image.film:
        torch.nn.init.normal_(conv.weight, std=0.1)


class UNetSpade(unittest.TestCase):
    def test_none_keys_unchanged(self):
        model, _ = make()
        self.assertFalse(any(k.startswith(("image.trunk.", "image.film.")) for k in model.state_dict()))

    def test_starts_as_none(self):
        base, cfg = make()
        spade, _ = make("image.cond=spade")
        missing, unexpected = spade.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all(k.startswith(("image.trunk.", "image.film.")) for k in missing))
        f, y0 = inputs(cfg)
        with torch.no_grad():
            zb, zs, yb, ys = base.initialize(f, y0), spade.initialize(f, y0), y0, y0
            for _ in range(3):
                zb, yb = base.step(f, zb, yb)
                zs, ys = spade.step(f, zs, ys)
                torch.testing.assert_close(ys, yb)

    def test_edges_depend_on_state(self):
        model, cfg = make("image.cond=spade")
        perturb(model)
        f, y0 = inputs(cfg)
        with torch.no_grad():
            z = model.initialize(f, y0)
            self.assertGreater(float((edges(model, f, y0, z) - edges(model, f, -y0, z)).abs().max()), 1e-4)

    def test_gradient_reaches_conditioning(self):
        model, cfg = make("image.cond=spade")
        model.train()
        f, y0 = inputs(cfg)
        _, y = model.step(f, model.initialize(f, y0), y0)
        y.pow(2).sum().backward()
        for conv in model.image.film:
            self.assertGreater(float(conv.weight.grad.abs().sum()), 0.0)

    def test_trunk_gets_gradient_after_init(self):
        model, cfg = make("image.cond=spade")
        perturb(model)
        model.train()
        f, y0 = inputs(cfg)
        _, y = model.step(f, model.initialize(f, y0), y0)
        y.pow(2).sum().backward()
        self.assertGreater(float(model.image.trunk[0].weight.grad.abs().sum()), 0.0)

    def test_odd_sizes_and_runner_prefix(self):
        model, cfg = make("image.cond=spade")
        perturb(model)
        for H, W in ((64, 64), (48, 80)):
            image = torch.rand(1, 3, H, W)
            trace4, calls = predict_tensor(TinyBase(), model, image, 4)
            trace2, _ = predict_tensor(TinyBase(), model, image, 2)
            self.assertEqual(calls, 4)
            self.assertTrue(abs(trace4[2] - trace2[2]).max() < 1e-5)

    def test_small_overhead(self):
        base, _ = make()
        spade, _ = make("image.cond=spade")
        n = lambda m: sum(p.numel() for p in m.image.parameters())
        self.assertIsInstance(spade.image, ImageUNet)
        self.assertLess(n(spade) - n(base), 60_000)


if __name__ == "__main__":
    unittest.main()
