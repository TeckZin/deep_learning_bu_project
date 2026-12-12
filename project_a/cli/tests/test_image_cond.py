"""image.cond (docs/experiments/DatedDevelopmentPlans/image_cnn_focus.md): the image CNN sees the loop state (y_t, z_t)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import unittest
from dataclasses import asdict

import torch

from submission.config import apply_overrides, config_from_json, config_to_json, get_config
from submission.image import packed_channels
from submission.model import build_refiner

C_X = 8


def make(cond, seed=0):
    cfg = apply_overrides(get_config("attempt11"), [f"image.cond={cond}"])
    torch.manual_seed(seed)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


def inputs(cfg, B=2, h=4, w=4):
    torch.manual_seed(1)
    f = torch.randn(B, C_X + packed_channels(cfg), h, w)
    y0 = torch.randn(B, 1, h * 16, w * 16) * 3
    return f, y0


def edges(model, f, y, z):
    _, image = model.split_features(f)
    return model.image(image, y, z)


class ImageCond(unittest.TestCase):
    def test_default_is_none(self):
        self.assertEqual(get_config("attempt11").image.cond, "none")
        self.assertEqual(get_config("attempt10").image.cond, "none")

    def test_none_keeps_checkpoint_keys(self):
        model, _ = make("none")
        keys = {k for k in model.state_dict() if k.startswith("image.")}
        self.assertEqual(keys, {f"image.net.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")})

    def test_spade_starts_as_none(self):
        base, cfg = make("none")
        spade, _ = make("spade")
        spade.load_state_dict(base.state_dict(), strict=False)    # same CNN weights, zero FiLM convs
        f, y0 = inputs(cfg)
        with torch.no_grad():
            zb, zs = base.initialize(f, y0), spade.initialize(f, y0)
            for _ in range(3):
                (zb, yb), (zs, ys) = base.step(f, zb, y0 if _ == 0 else yb), spade.step(f, zs, y0 if _ == 0 else ys)
                torch.testing.assert_close(ys, yb)

    def test_edges_depend_on_state(self):
        for cond in ("concat", "spade"):
            model, cfg = make(cond)
            if cond == "spade":                                    # move off the zero init
                for conv in model.image.film:
                    torch.nn.init.normal_(conv.weight, std=0.1)
            f, y0 = inputs(cfg)
            with torch.no_grad():
                z = model.initialize(f, y0)
                e1, e2 = edges(model, f, y0, z), edges(model, f, -y0, z)
            self.assertGreater(float((e1 - e2).abs().max()), 1e-4, cond)

    def test_none_edges_ignore_state(self):
        model, cfg = make("none")
        f, y0 = inputs(cfg)
        with torch.no_grad():
            z = model.initialize(f, y0)
            torch.testing.assert_close(edges(model, f, y0, z), edges(model, f, -y0, z))

    def test_gradient_reaches_conditioning(self):
        for cond, param in (("concat", lambda m: m.image.net[0].weight), ("spade", lambda m: m.image.film[0].weight)):
            model, cfg = make(cond)
            model.train()
            f, y0 = inputs(cfg)
            z = model.initialize(f, y0)
            _, y = model.step(f, z, y0)
            y.pow(2).sum().backward()
            self.assertGreater(float(param(model).grad.abs().sum()), 0.0, cond)

    def test_unroll_shapes(self):
        for cond in ("concat", "spade"):
            model, cfg = make(cond)
            f, y0 = inputs(cfg)
            with torch.no_grad():
                z, y = model.initialize(f, y0), y0
                for _ in range(8):
                    z, y = model.step(f, z, y)
            self.assertEqual(y.shape, y0.shape)
            self.assertTrue(bool(torch.isfinite(y).all()))

    def test_small(self):
        base, _ = make("none")
        for cond, limit in (("concat", 5_000), ("spade", 40_000)):
            model, _ = make(cond)
            extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
            self.assertLess(extra, limit, cond)

    def test_old_config_json_loads_as_none(self):
        raw = json.loads(config_to_json(get_config("attempt11")))
        del raw["image"]["cond"], raw["image"]["cond_hidden"]   # checkpoint written before cond existed
        self.assertEqual(asdict(config_from_json(json.dumps(raw))), asdict(get_config("attempt11")))

    def test_bad_cond(self):
        with self.assertRaises(ValueError):
            make("film")


if __name__ == "__main__":
    unittest.main()
