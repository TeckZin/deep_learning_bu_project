"""head.coarse: how tokens become the coarse map (docs/experiments/attempt10_patch_seams.md, fixes C and D)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import unittest

import torch

from submission.config import apply_overrides, config_from_json, config_to_json, get_config
from submission.model import build_refiner
from submission.output_heads import coarse_map, coarse_size, tent_window

P = 16


def ramp_tokens(h, w, n, step=1.0):
    """Every token writes one constant value over its whole output; the value rises by `step` per token
    row and by step/2 per token column, so neighbouring tokens always disagree."""
    i = torch.arange(h, dtype=torch.float32)[:, None]
    j = torch.arange(w, dtype=torch.float32)[None, :]
    v = (step * i + 0.5 * step * j).reshape(1, h * w, 1)
    return v.expand(1, h * w, n).clone()


def max_jump(m):
    """Largest change between neighbouring pixels, vertically or horizontally."""
    return max((m[..., 1:, :] - m[..., :-1, :]).abs().max().item(),
               (m[..., :, 1:] - m[..., :, :-1]).abs().max().item())


class CoarseMapTests(unittest.TestCase):
    def test_constant_prediction_stays_constant(self):
        # The fixed tent windows sum to 1 (normalized at the border), so no seam and no border dimming.
        for mode, sub in (("shuffle", 1), ("bilinear", 4), ("bilinear", 1), ("overlap", 1)):
            h, w = 5, 7
            x = torch.full((2, h * w, coarse_size(P, mode, sub)), 0.37)
            out = coarse_map(x, h, w, P, mode, sub)
            self.assertEqual(tuple(out.shape), (2, 1, h * P, w * P), mode)
            torch.testing.assert_close(out, torch.full_like(out, 0.37), msg=mode)

    def test_tent_windows_sum_to_one(self):
        t = tent_window(P)
        torch.testing.assert_close(t[:P] + t[P:], torch.ones(P))
        self.assertTrue(bool((t > 0).all()))

    def test_shuffle_has_seams_bilinear_and_overlap_do_not(self):
        # Neighbouring tokens differ by up to 1.5 (one row + one column step). pixel_shuffle puts the whole
        # difference into one pixel step at the block edge; bilinear spreads it over the distance between
        # sub-grid values (P / sub px), and overlap over a whole patch (P px).
        h, w, step = 6, 6, 1.0
        cases = {("shuffle", 1): step, ("bilinear", 4): step / (P // 4), ("bilinear", 1): step / P,
                 ("overlap", 1): step / P}
        for (mode, sub), bound in cases.items():
            out = coarse_map(ramp_tokens(h, w, coarse_size(P, mode, sub), step), h, w, P, mode, sub)
            jump = max_jump(out[..., P:-P, P:-P])            # interior: the image border is a separate case
            if mode == "shuffle":
                self.assertAlmostEqual(jump, step, places=5)   # the full token difference in one pixel: a seam
            else:
                self.assertLessEqual(jump, bound + 1e-5, f"{mode} sub={sub}: jump {jump}")

    def test_overlap_follows_each_tokens_own_detail_at_its_centre(self):
        # Overlap keeps per-token detail: where only one token is non-zero, the map is that token's own
        # pattern times the tent, so its centre pixels show its values.
        h, w = 3, 3
        x = torch.zeros(1, h * w, coarse_size(P, "overlap", 1))
        pattern = torch.randn(2 * P, 2 * P)
        x[0, 4] = pattern.reshape(-1)                         # the centre token
        out = coarse_map(x, h, w, P, "overlap", 1)[0, 0]
        t = tent_window(P)
        expected = pattern * torch.outer(t, t)                # its block, before neighbours' (zero) share
        torch.testing.assert_close(out[P // 2:P // 2 + 2 * P, P // 2:P // 2 + 2 * P], expected)

    def test_gradients_reach_every_token(self):
        for mode, sub in (("bilinear", 4), ("overlap", 1)):
            h, w = 4, 5
            x = torch.randn(1, h * w, coarse_size(P, mode, sub), requires_grad=True)
            coarse_map(x, h, w, P, mode, sub).square().sum().backward()
            self.assertTrue(bool((x.grad.abs().sum(-1) > 0).all()), mode)

    def test_bad_settings_fail_early(self):
        with self.assertRaises(ValueError):
            coarse_size(P, "nearest", 1)
        with self.assertRaises(ValueError):
            coarse_size(P, "bilinear", 3)                    # must divide the patch
        with self.assertRaises(ValueError):
            coarse_size(15, "overlap", 1)


class HeadConfigTests(unittest.TestCase):
    def test_default_is_unchanged_and_old_checkpoints_load(self):
        cfg = get_config("attempt10")
        self.assertEqual(cfg.head.coarse, "shuffle")
        raw = json.loads(config_to_json(cfg))
        del raw["head"]["coarse"], raw["head"]["coarse_sub"]  # a config stored before this option existed
        self.assertEqual(config_from_json(json.dumps(raw)), cfg)
        model = build_refiner(384 + 768, cfg)
        self.assertEqual(model.head.proj.out_features, P * P)

    def test_refiner_runs_with_each_mode(self):
        # Full attempt10 refiner (image packed into f) and the attempt7 head, through 2 steps with backward,
        # also when the mask is not a multiple of the patch (the head then resizes the coarse map).
        cases = [("attempt10", 384 + 768, "bilinear", 16), ("attempt10", 384 + 768, "overlap", 4 * P * P),
                 ("attempt7", 384, "bilinear", 16), ("attempt7", 384, "overlap", 4 * P * P)]
        torch.manual_seed(0)
        for preset, channels, mode, outputs in cases:
            cfg = apply_overrides(get_config(preset), [f"head.coarse={mode}", "core.layers=1"])
            model = build_refiner(channels, cfg)
            self.assertEqual(model.head.proj.out_features, outputs, (preset, mode))
            for size in (128, 120):
                f = torch.randn(1, channels, 8, 8)
                y = torch.randn(1, 1, size, size)
                z = model.initialize(f, y)
                for _ in range(2):
                    z, y = model.step(f, z, y)
                self.assertEqual(tuple(y.shape), (1, 1, size, size), (preset, mode, size))
                y.mean().backward()
                self.assertIsNotNone(model.head.proj.weight.grad, (preset, mode))
                model.zero_grad()

    def test_parameter_counts(self):
        def total(mode):
            cfg = apply_overrides(get_config("attempt10"), [f"head.coarse={mode}"])
            return sum(p.numel() for p in build_refiner(384 + 768, cfg).parameters())
        base = total("shuffle")
        self.assertEqual(base - total("bilinear"), (256 * 256 + 256) - (256 * 16 + 16))
        self.assertEqual(total("overlap") - base, (256 * 1024 + 1024) - (256 * 256 + 256))


if __name__ == "__main__":
    unittest.main()
