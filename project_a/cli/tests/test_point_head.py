"""K7 point head (submission/point_head.py): budgeted, uncertainty-picked per-pixel refinement inside step()."""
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
from submission.point_head import gather_at, gather_window, sample_at, select_points

C_X = 8


def make(cfg_overrides=()):
    cfg = apply_overrides(get_config("attempt11"), ["point.use=true", *cfg_overrides])
    torch.manual_seed(0)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


def inputs(cfg, B=2, h=4, w=4):
    torch.manual_seed(1)
    f = torch.randn(B, C_X + packed_channels(cfg), h, w)
    y0 = torch.randn(B, 1, h * 16, w * 16) * 3
    return f, y0


class Helpers(unittest.TestCase):
    def test_select_points_eval_picks_smallest_abs_logit(self):
        y = torch.arange(1.0, 65.0).reshape(1, 1, 8, 8)
        y[0, 0, 3, 5], y[0, 0, 6, 1] = -0.1, 0.2
        idx = select_points(y, 2, training=False)
        self.assertEqual(set(idx[0].tolist()), {3 * 8 + 5, 6 * 8 + 1})

    def test_select_points_training_budget(self):
        y = torch.randn(3, 1, 16, 16)
        idx = select_points(y, 20, training=True)
        self.assertEqual(tuple(idx.shape), (3, 20))
        self.assertTrue(bool((idx >= 0).all() and (idx < 256).all()))

    def test_sample_at_full_res_equals_gather(self):
        m = torch.randn(2, 3, 8, 8)
        idx = torch.randint(64, (2, 10))
        torch.testing.assert_close(sample_at(m, idx, 8, 8), gather_at(m, idx))

    def test_gather_window(self):
        img = torch.randn(1, 3, 9, 9)
        idx = torch.tensor([[4 * 9 + 4, 0]])                       # centre pixel, and the corner (replicated)
        win = gather_window(img, idx, 3)
        torch.testing.assert_close(win[0, 0].reshape(3, 3, 3), img[0, :, 3:6, 3:6])
        corner = win[0, 1].reshape(3, 3, 3)
        torch.testing.assert_close(corner[:, 1:, 1:], img[0, :, 0:2, 0:2])
        torch.testing.assert_close(corner[:, 0, 0], img[0, :, 0, 0])


class PointHeadInModel(unittest.TestCase):
    def test_identity_at_init(self):
        model, cfg = make()
        f, y0 = inputs(cfg)
        with torch.no_grad():
            z = model.initialize(f, y0)
            _, y_with = model.step(f, z, y0)
            points, model.points = model.points, None
            _, y_without = model.step(f, z, y0)
            model.points = points
        torch.testing.assert_close(y_with, y_without)

    def test_changes_only_the_budget_of_most_uncertain_pixels(self):
        model, cfg = make(["point.budget=0.05"])
        torch.nn.init.normal_(model.points.out.weight, std=0.5)
        torch.nn.init.constant_(model.points.out.bias, 1.0)
        f, y0 = inputs(cfg)
        with torch.no_grad():
            z = model.initialize(f, y0)
            points, model.points = model.points, None
            _, dense = model.step(f, z, y0)
            model.points = points
            _, y = model.step(f, z, y0)
        H, W = y0.shape[-2:]
        n = int(0.05 * H * W)
        for b in range(y.shape[0]):
            changed = (y[b] != dense[b]).flatten().nonzero()[:, 0]
            self.assertLessEqual(changed.numel(), n)
            self.assertGreater(changed.numel(), n // 2)
            expected = dense[b].abs().flatten().topk(n, largest=False).indices
            self.assertTrue(set(changed.tolist()) <= set(expected.tolist()))

    def test_eval_is_deterministic_and_prefix_consistent(self):
        model, cfg = make()
        torch.nn.init.normal_(model.points.out.weight, std=0.5)
        f, y0 = inputs(cfg)
        with torch.no_grad():
            runs = []
            for _ in range(2):
                z, y, ys = model.initialize(f, y0), y0, []
                for _ in range(4):
                    z, y = model.step(f, z, y)
                    ys.append(y)
                runs.append(ys)
        for a, b in zip(*runs):
            torch.testing.assert_close(a, b)

    def test_gradient_reaches_point_mlp(self):
        model, cfg = make()
        model.train()
        f, y0 = inputs(cfg)
        z = model.initialize(f, y0)
        _, y = model.step(f, z, y0)
        y.sum().backward()
        self.assertGreater(float(model.points.out.weight.grad.abs().sum()), 0.0)

    def test_small_and_off_by_default(self):
        self.assertFalse(get_config("attempt11").point.use)
        model, cfg = make()
        n = sum(q.numel() for q in model.points.parameters())
        self.assertLess(n, 400_000)                         # with C_X = 384 + 1 it is about 150k

    def test_old_config_json_loads_with_point_off(self):
        raw = json.loads(config_to_json(get_config("attempt11")))
        del raw["point"]                                  # checkpoint written before point existed
        cfg = config_from_json(json.dumps(raw))
        self.assertEqual(asdict(cfg), asdict(get_config("attempt11")))

    def test_slots_refiner_rejects_point(self):
        for flag in ("point.use", "point.pre_use"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                cfg = apply_overrides(get_config("attempt7"), [f"{flag}=true"])
                build_refiner(C_X, cfg)

    def test_existing_late_checkpoint_loads_without_early_reader(self):
        late, cfg = make()
        raw = json.loads(config_to_json(cfg))
        del raw["point"]["pre_use"]
        old_cfg = config_from_json(json.dumps(raw))
        rebuilt = build_refiner(C_X + packed_channels(cfg), old_cfg)
        rebuilt.load_state_dict(late.state_dict(), strict=True)
        self.assertIsNone(rebuilt.pre_points)
        self.assertIsNotNone(rebuilt.points)


class EarlyPointReaderInModel(unittest.TestCase):
    def test_point_counts_follow_incoming_mask_and_complete_patch_grid(self):
        model, cfg = make(["point.pre_use=true", "point.use=false", "point.budget=0.003"])
        f, _ = inputs(cfg, B=1, h=2, w=2)
        y = torch.full((1, 1, 35, 37), 5.0)
        y[..., 32:, :] = 0
        y[..., :, 32:] = 0
        y[0, 0, 2, 18], y[0, 0, 15, 31], y[0, 0, 18, 2] = 0.1, -0.2, 0.3
        with torch.no_grad():
            model.pre_points.project.weight[0, -1] = 1
            received = []
            with model.core.register_forward_pre_hook(lambda _, args: received.append(args[0])):
                z = model.initialize(f, y)
                model.step(f, z, y)
                model.pre_points = None
                model.step(f, z, y)
        difference = received[0] - received[1]
        expected = torch.zeros_like(difference)
        expected[0, :, 0] = torch.tensor([0., 2., 1., 0.])
        torch.testing.assert_close(difference, expected)

    def test_early_projection_gets_gradient_and_starts_as_identity(self):
        model, cfg = make(["point.pre_use=true", "point.use=false"])
        baseline, _ = make(["point.use=false"])
        f, y0 = inputs(cfg, B=1, h=2, w=2)
        z = model.initialize(f, y0)
        next_z, y = model.step(f, z, y0)
        with torch.no_grad():
            base_z, base_y = baseline.step(f, z, y0)
        torch.testing.assert_close(next_z, base_z, rtol=0, atol=0)
        torch.testing.assert_close(y, base_y, rtol=0, atol=0)
        y.square().mean().backward()
        self.assertGreater(float(model.pre_points.project.weight.grad.abs().sum()), 0.0)

    def test_two_pass_prefix_matches_four_with_early_only_and_both(self):
        for late in ("false", "true"):
            with self.subTest(late=late), torch.no_grad():
                model, cfg = make(["point.pre_use=true", f"point.use={late}"])
                torch.nn.init.normal_(model.pre_points.project.weight, std=0.02)
                if model.points is not None:
                    torch.nn.init.normal_(model.points.out.weight, std=0.02)
                f, y0 = inputs(cfg, B=1, h=2, w=2)
                prefixes = []
                for passes in (2, 4):
                    z, y = model.initialize(f, y0), y0
                    for i in range(passes):
                        z, y = model.step(f, z, y)
                        if i == 1:
                            prefixes.append((z, y))
                torch.testing.assert_close(prefixes[0], prefixes[1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
