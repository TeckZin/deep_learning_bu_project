"""Training unroll with mid-loop damage (--yt-aug): y_t fed into one random later step is damaged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import random
import unittest
from types import SimpleNamespace

import torch

import json
import tempfile
from dataclasses import asdict

from submission.config import apply_overrides, get_config
from train import build_parser, check_run_dir, unroll, warmup_steps, yt_damage


class RecordingModel:
    """step() adds 1 to y and records the y it was handed, so we can see exactly what each step received."""
    def __init__(self):
        self.inputs = []

    def initialize(self, features, y0):
        return torch.zeros(1)

    def step(self, features, state, y):
        self.inputs.append(y.clone())
        return state + 1, y + 1.0


def mark(y):
    return y - 100.0                                         # an unmistakable "damage"


class UnrollTests(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        self.y0 = torch.zeros(1, 1, 8, 8)

    def test_no_damage_is_the_plain_loop(self):
        m = RecordingModel()
        out = unroll(m, None, self.y0, 4, detach_y=True)
        for t, y in enumerate(out, 1):
            torch.testing.assert_close(y, self.y0 + t)
        for t, y in enumerate(m.inputs):                       # step t+1 got y_t
            torch.testing.assert_close(y, self.y0 + t)

    def test_no_damage_draws_no_random_numbers(self):
        # Training with --yt-aug 0 must be bit-identical to before: the unroll may not consume the RNG.
        random.seed(5)
        unroll(RecordingModel(), None, self.y0, 4, detach_y=True)
        after = random.random()
        random.seed(5)
        self.assertEqual(after, random.random())

    def test_exactly_one_later_step_gets_damaged_input(self):
        seen = set()
        for _ in range(60):
            m = RecordingModel()
            out = unroll(m, None, self.y0, 4, detach_y=True, damage=mark)
            # a step was handed damage if its input is not the previous step's output (y0 for step 1)
            previous = [self.y0] + out[:-1]
            damaged = [t for t, (y, prev) in enumerate(zip(m.inputs, previous)) if not torch.equal(y, prev)]
            self.assertEqual(len(damaged), 1)
            t = damaged[0]
            self.assertIn(t, (1, 2, 3))                        # never y0 (that is --y0-aug's job)
            seen.add(t)
            torch.testing.assert_close(m.inputs[t], mark(out[t - 1]))
            # outputs before the damaged step are the model's own undamaged answers
            for k in range(t):
                torch.testing.assert_close(out[k], self.y0 + k + 1)
            # later steps continue from the damaged answer (they have to repair it)
            torch.testing.assert_close(out[t], m.inputs[t] + 1)
        self.assertEqual(seen, {1, 2, 3})                      # every later step gets picked

    def test_single_step_is_never_damaged(self):
        m = RecordingModel()
        unroll(m, None, self.y0, 1, detach_y=True, damage=mark)
        torch.testing.assert_close(m.inputs[0], self.y0)

    def test_yt_damage_follows_y0_aug_kind(self):
        target = torch.zeros(2, 1, 64, 64)
        target[..., 30:34] = 1
        y = torch.where(target > 0, 4.0, -4.0)
        off = SimpleNamespace(yt_aug=0.0, y0_aug_kind="offgrid")
        self.assertIsNone(yt_damage(off, 16, target))
        for kind in ("offgrid", "grid"):
            fn = yt_damage(SimpleNamespace(yt_aug=1.0, y0_aug_kind=kind), 16, target)
            out = fn(y)
            self.assertEqual(out.shape, y.shape)
            self.assertGreater(float((out - y).abs().max()), 1e-3, kind)

    def test_flag(self):
        p = build_parser()
        self.assertEqual(p.parse_args([]).yt_aug, 0.0)
        self.assertEqual(p.parse_args(["--yt-aug", "0.5"]).yt_aug, 0.5)


class GradModel:
    """step() = y + w with a learnable w, so we can see which steps carry gradient."""
    def __init__(self):
        self.w = torch.ones(1, requires_grad=True)

    def initialize(self, features, y0):
        return torch.zeros(1)

    def step(self, features, state, y):
        return state + 1, y + self.w


class WarmupTests(unittest.TestCase):
    """K3 (--nograd-steps): no-grad warm-up steps before the trained stretch."""
    def setUp(self):
        self.y0 = torch.zeros(1, 1, 4, 4)

    def test_warm_outputs_are_later_loop_positions(self):
        m = RecordingModel()
        out = unroll(m, None, self.y0, 4, detach_y=True, warm=3)
        self.assertEqual(len(out), 4)                            # still `steps` outputs (and losses)
        for t, y in enumerate(out, 1):
            torch.testing.assert_close(y, self.y0 + 3 + t)       # positions 4..7 of the loop
        self.assertEqual(len(m.inputs), 7)

    def test_warm_steps_carry_no_gradient(self):
        m = GradModel()
        out = unroll(m, None, self.y0, 2, warm=3)
        self.assertFalse(out[0].grad_fn is None)
        out[-1].sum().backward()
        # y5 = y0 + 5w, but the 3 warm-up steps are constants: d/dw = 2 per pixel (2 trained steps), not 5
        self.assertAlmostEqual(float(m.w.grad), 2 * self.y0.numel())

    def test_inputs_are_what_each_trained_step_was_handed(self):
        fed = []
        out = unroll(RecordingModel(), None, self.y0, 3, detach_y=True, warm=2, inputs=fed)
        self.assertEqual(len(fed), 3)
        for x, prev in zip(fed, [self.y0 + 2] + out[:-1]):
            torch.testing.assert_close(x, prev)
            self.assertIsNone(x.grad_fn)

    def test_warmup_steps_draws(self):
        off = SimpleNamespace(nograd_steps=0, nograd_prob=0.5)
        random.seed(3)
        self.assertEqual(warmup_steps(off), 0)
        after = random.random()
        random.seed(3)
        self.assertEqual(after, random.random())               # off: no random numbers consumed
        on = SimpleNamespace(nograd_steps=3, nograd_prob=0.5)
        draws = [warmup_steps(on) for _ in range(2000)]
        self.assertEqual(set(draws), {0, 1, 2, 3})
        self.assertAlmostEqual(draws.count(0) / len(draws), 0.5, delta=0.05)

    def test_flags(self):
        a = build_parser().parse_args([])
        self.assertEqual((a.nograd_steps, a.nograd_prob, a.no_harm_weight), (0, 0.5, 0.0))


class ResumeCompatibilityTests(unittest.TestCase):
    """A run started by older code (run.json without newer config fields) can be resumed by newer code."""

    def test_missing_new_config_field_still_resumes_but_a_real_change_does_not(self):
        cfg = get_config("attempt11")
        new = {"run": "x", "lr": 3e-4, "refiner_cfg": asdict(cfg)}
        old = json.loads(json.dumps(new))
        del old["refiner_cfg"]["head"]["dy_cap"]                        # written before head.dy_cap existed
        p = build_parser()
        with tempfile.TemporaryDirectory() as d:
            run_file = Path(d) / "run.json"
            run_file.write_text(json.dumps(old))
            check_run_dir(run_file, new, SimpleNamespace(resume=True), p, "resume.pt")   # no error
            changed = dict(new, refiner_cfg=asdict(apply_overrides(cfg, ["head.dy_cap=4"])))
            with self.assertRaises(SystemExit):
                check_run_dir(run_file, changed, SimpleNamespace(resume=True), p, "resume.pt")

    def test_flag_added_later_resumes_at_its_default_only(self):
        p = build_parser()
        old = {"run": "x", "lr": 3e-4}                                   # written before --nograd-steps existed
        with tempfile.TemporaryDirectory() as d:
            run_file = Path(d) / "run.json"
            run_file.write_text(json.dumps(old))
            check_run_dir(run_file, dict(old, nograd_steps=0), SimpleNamespace(resume=True), p, "r.pt")
            with self.assertRaises(SystemExit):
                check_run_dir(run_file, dict(old, nograd_steps=4), SimpleNamespace(resume=True), p, "r.pt")


if __name__ == "__main__":
    unittest.main()
