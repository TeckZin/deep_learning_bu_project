"""image.to_tokens / image.to_head (docs/experiments/DatedDevelopmentPlans/image_cnn_focus.md): where the image CNN's E goes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import unittest

import torch

from submission.config import apply_overrides, config_from_json, config_to_json, get_config
from submission.image import packed_channels
from submission.model import build_refiner

C_X = 8


def make(*overrides, seed=0):
    cfg = apply_overrides(get_config("attempt11"), list(overrides))
    torch.manual_seed(seed)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


def run(model, cfg, image_scale=1.0, steps=2):
    torch.manual_seed(1)
    f = torch.randn(2, C_X + packed_channels(cfg), 4, 4)
    n = packed_channels(cfg)
    if n:
        f[:, -n:] *= image_scale
    y = torch.randn(2, 1, 64, 64) * 3
    with torch.no_grad():
        z = model.initialize(f, y)
        for _ in range(steps):
            z, y = model.step(f, z, y)
    return y


class ImageRouting(unittest.TestCase):
    def test_defaults_on(self):
        for name in ("attempt10", "attempt11"):
            self.assertTrue(get_config(name).image.to_tokens)
            self.assertTrue(get_config(name).image.to_head)

    def test_old_config_json_loads_both_on(self):
        raw = json.loads(config_to_json(get_config("attempt11")))
        del raw["image"]["to_tokens"], raw["image"]["to_head"]
        cfg = config_from_json(json.dumps(raw))
        self.assertTrue(cfg.image.to_tokens and cfg.image.to_head)

    def test_default_keeps_checkpoint_keys(self):
        full, _ = make()
        ref, _ = make("image.to_tokens=true", "image.to_head=true")
        self.assertEqual({k: v.shape for k, v in full.state_dict().items()},
                         {k: v.shape for k, v in ref.state_dict().items()})

    def test_input_widths(self):
        full, cfg = make()
        hidden = cfg.image.hidden
        no_tok, _ = make("image.to_tokens=false")
        no_head, _ = make("image.to_head=false")
        sd_full, sd_tok, sd_head = full.state_dict(), no_tok.state_dict(), no_head.state_dict()
        self.assertEqual(sd_full["tok.tok_x.0.weight"].shape[1] - hidden, sd_tok["tok.tok_x.0.weight"].shape[1])
        self.assertEqual(sd_full["tok.tok_x.0.weight"].shape, sd_head["tok.tok_x.0.weight"].shape)
        head_in = [k for k, v in sd_full.items() if k.startswith("head.") and v.dim() == 4
                   and v.shape[1] != sd_head[k].shape[1]]
        self.assertEqual(len(head_in), 1)
        self.assertEqual(sd_full[head_in[0]].shape[1] - hidden, sd_head[head_in[0]].shape[1])
        for k, v in sd_head.items():                      # head off leaves the tokenizer and core untouched
            if not k.startswith("head."):
                self.assertEqual(v.shape, sd_full[k].shape, k)

    def test_image_still_matters_on_each_path(self):
        for flag in ("image.to_tokens=false", "image.to_head=false"):
            model, cfg = make(flag)
            a, b = run(model, cfg, 1.0), run(model, cfg, 2.0)
            self.assertGreater((a - b).abs().max().item(), 1e-6, flag)

    def test_both_off_rejected(self):
        with self.assertRaises(ValueError):
            make("image.to_tokens=false", "image.to_head=false")

    def test_point_head_needs_head_path(self):
        with self.assertRaises(ValueError):
            make("image.to_head=false", "point.use=true")

    def test_no_image_runs(self):
        model, cfg = make("image.use=false")
        self.assertIsNone(model.image)
        self.assertEqual(packed_channels(cfg), 0)
        self.assertEqual(run(model, cfg).shape, (2, 1, 64, 64))


if __name__ == "__main__":
    unittest.main()
