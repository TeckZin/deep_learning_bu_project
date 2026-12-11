"""image.trunk (B1, docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md): flat full-res CNN vs image-only U-Net."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import unittest

import torch

from predict import predict_tensor
from submission.config import apply_overrides, config_from_json, config_to_json, get_config
from submission.image import ImageCNN, ImageUNet, packed_channels
from submission.model import build_refiner
from tests.test_carry_tokens import C_X, TinyBase


def make(name, *overrides):
    cfg = apply_overrides(get_config(name), list(overrides))
    torch.manual_seed(0)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


class Trunk(unittest.TestCase):
    def test_presets_flat(self):
        for name in ("attempt10", "attempt11", "attempt12"):
            self.assertEqual(get_config(name).image.trunk, "flat")

    def test_old_config_json_loads_flat(self):
        raw = json.loads(config_to_json(get_config("attempt11")))
        del raw["image"]["trunk"], raw["image"]["trunk_channels"]
        cfg = config_from_json(json.dumps(raw))
        self.assertEqual(cfg.image.trunk, "flat")
        self.assertEqual(cfg, get_config("attempt11"))

    def test_flat_keys_unchanged(self):
        model, _ = make("attempt11")
        self.assertIsInstance(model.image, ImageCNN)
        self.assertEqual(sorted(k for k in model.state_dict() if k.startswith("image.")),
                         ["image.net.0.bias", "image.net.0.weight", "image.net.2.bias", "image.net.2.weight",
                          "image.net.4.bias", "image.net.4.weight"])

    def test_unet_output_and_size(self):
        cfg = get_config("attempt11").image
        cfg = apply_overrides(get_config("attempt11"), ["image.trunk=unet"]).image
        net = ImageUNet(cfg).eval()
        for H, W in ((64, 64), (40, 56), (72, 24)):
            with torch.no_grad():
                e = net(torch.randn(2, 3, H, W))
            self.assertEqual(tuple(e.shape), (2, cfg.hidden, H, W))
        n = sum(p.numel() for p in net.parameters())
        self.assertTrue(500_000 < n < 1_500_000, n)

    def test_unet_rejects_concat(self):
        cfg = apply_overrides(get_config("attempt11"), ["image.trunk=unet", "image.cond=concat"])
        with self.assertRaises(ValueError):
            build_refiner(C_X + packed_channels(cfg), cfg)

    def test_unet_only_changes_image_keys(self):
        flat, _ = make("attempt11")
        unet, _ = make("attempt11", "image.trunk=unet")
        rest = lambda m: {k: v.shape for k, v in m.state_dict().items() if not k.startswith("image.")}
        self.assertEqual(rest(flat), rest(unet))
        self.assertIsInstance(unet.image, ImageUNet)

    def test_runner_and_prefix(self):
        for name in ("attempt11", "attempt12"):
            model, _ = make(name, "image.trunk=unet")
            image = torch.rand(1, 3, 64, 64)
            trace4, calls = predict_tensor(TinyBase(), model, image, 4)
            trace2, _ = predict_tensor(TinyBase(), model, image, 2)
            self.assertEqual(calls, 4)
            self.assertTrue(abs(trace4[2] - trace2[2]).max() < 1e-5)


if __name__ == "__main__":
    unittest.main()
