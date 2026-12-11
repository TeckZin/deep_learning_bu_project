"""--skel-recall-weight (docs/experiments/DatedDevelopmentPlans/next_round_plan.md §2): skeleton recall loss, hole-proof by construction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch

from losses import seg_loss, seg_terms, skeleton_recall_loss, skeleton_tube
from tests.test_losses import BIG, masks


def logits_of(mask):
    return (2 * mask - 1) * BIG


class SkeletonRecall(unittest.TestCase):
    def setUp(self):
        _, self.t = masks()
        self.valid = torch.ones_like(self.t)
        self.tube = skeleton_tube(self.t, self.valid)

    def loss(self, mask):
        return skeleton_recall_loss(logits_of(mask), self.t, self.valid).item()

    def test_tube_inside_road_and_thin(self):
        self.assertTrue(bool((self.tube <= self.t).all()))
        self.assertGreater(self.tube.sum().item(), 0)
        self.assertLess(self.tube.sum().item(), 0.6 * self.t.sum().item())

    def test_perfect_is_zero_empty_is_one(self):
        self.assertAlmostEqual(self.loss(self.t), 0.0, places=5)
        self.assertGreater(self.loss(torch.zeros_like(self.t)), 0.99)

    def test_pinholes_never_help(self):
        """The clDice exploit: 1-px holes must not lower the loss. On the centreline they raise it, off it they are neutral."""
        full = self.loss(self.t)
        on, off = self.t.clone(), self.t.clone()
        ys, xs = torch.nonzero(self.tube[0, 0] > 0.5, as_tuple=True)
        on[0, 0, ys[::7], xs[::7]] = 0
        edge = (self.t > 0) & (self.tube < 1e-6)
        ye, xe = torch.nonzero(edge[0, 0], as_tuple=True)
        off[0, 0, ye[::7], xe[::7]] = 0
        self.assertGreater(self.loss(on), full + 1e-4)
        self.assertAlmostEqual(self.loss(off), full, places=6)

    def test_monotone_in_probability(self):
        """Raising the road probability anywhere never raises the loss (gradient wrt logits <= 0)."""
        y = torch.randn_like(self.t, requires_grad=True)
        skeleton_recall_loss(y, self.t, self.valid).backward()
        self.assertTrue(bool((y.grad <= 0).all()))
        self.assertTrue(bool((y.grad[self.tube == 0] == 0).all()))

    def test_seg_loss_weight(self):
        p, t = masks()
        y = logits_of(p) * 0.1
        base = seg_loss(y, t, self.valid, 1.0, 0.25, 4.0, 0.0, 0.0, 0.0)
        self.assertEqual(seg_loss(y, t, self.valid, 1.0, 0.25, 4.0, 0.0, 0.0, 0.0, 0.0).item(), base.item())
        w = seg_loss(y, t, self.valid, 1.0, 0.25, 4.0, 0.0, 0.0, 0.0, 0.1)
        self.assertAlmostEqual(w.item(), base.item() + 0.1 * skeleton_recall_loss(y, t, self.valid).item(), places=5)
        terms = seg_terms(y, t, self.valid, 1.0, 0.25, 4.0, 0.0, 0.0, 0.0, 0.1)
        total = sum(v for v in terms.values() if v is not None)
        self.assertAlmostEqual(total.item(), w.item(), places=5)

    def test_no_road_batch_skips(self):
        z = torch.zeros_like(self.t)
        y = torch.randn_like(self.t)
        self.assertEqual(seg_loss(y, z, self.valid, skel_recall_weight=0.1).item(),
                         seg_loss(y, z, self.valid).item())


if __name__ == "__main__":
    unittest.main()
