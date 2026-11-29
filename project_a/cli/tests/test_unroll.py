"""Training unroll with mid-loop damage (--yt-aug): y_t fed into one random later step is damaged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import random
import unittest
from types import SimpleNamespace

import torch

from train import build_parser, unroll, yt_damage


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


if __name__ == "__main__":
    unittest.main()
