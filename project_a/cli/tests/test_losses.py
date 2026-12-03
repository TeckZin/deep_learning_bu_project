"""Soft IoU / soft Boundary IoU losses (lossmix) and seg_loss backward compatibility."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import numpy as np
from scipy.ndimage import binary_erosion
import torch

from losses import no_harm_loss, seg_loss, soft_biou_loss, soft_iou_loss

BIG = 50.0                                     # logit so large that sigmoid is exactly 0 / 1 in fp32


def masks():
    """Two overlapping binary road masks away from the image frame, [1, 1, 64, 64]."""
    t = torch.zeros(1, 1, 64, 64)
    t[..., 10:54, 20:30] = 1                   # vertical road
    t[..., 30:38, 8:56] = 1                    # crossing road
    p = torch.roll(t, shifts=2, dims=-1)       # same roads, 2 px to the right
    p[..., 40:54, :] = 0                       # and the lower part missing
    return p, t


def hard_iou(a, b):
    a, b = a.bool().numpy(), b.bool().numpy()
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def hard_biou(a, b):
    """metrics.py boundary: mask minus three 3x3 erosions (no frame margin needed: masks are inside)."""
    def band(m):
        m = m.bool().numpy()[0, 0]
        return m & ~binary_erosion(m, structure=np.ones((3, 3), bool), iterations=3, border_value=0)
    ba, bb = band(a), band(b)
    return np.count_nonzero(ba & bb) / np.count_nonzero(ba | bb)


class SoftLosses(unittest.TestCase):
    def setUp(self):
        self.p, self.t = masks()
        self.valid = torch.ones_like(self.t)
        self.logits = (self.p * 2 - 1) * BIG   # binary prediction as logits

    def test_soft_iou_matches_metric_on_binary_masks(self):
        loss = soft_iou_loss(self.logits, self.t, self.valid).item()
        inter, union = (self.p * self.t).sum().item(), ((self.p + self.t) > 0).sum().item()
        self.assertAlmostEqual(1 - loss, (inter + 1) / (union + 1), places=5)
        self.assertAlmostEqual(1 - loss, hard_iou(self.p, self.t), delta=0.01)

    def test_soft_biou_matches_metric_on_binary_masks(self):
        loss = soft_biou_loss(self.logits, self.t, self.valid).item()
        self.assertAlmostEqual(1 - loss, hard_biou(self.p, self.t), delta=0.01)

    def test_perfect_and_disjoint(self):
        perfect = (self.t * 2 - 1) * BIG
        self.assertLess(soft_iou_loss(perfect, self.t, self.valid).item(), 1e-3)
        self.assertLess(soft_biou_loss(perfect, self.t, self.valid).item(), 1e-3)
        disjoint = (0.5 - self.t) * 2 * BIG    # road predicted exactly where there is none
        self.assertGreater(soft_iou_loss(disjoint, self.t, self.valid).item(), 0.99)
        self.assertGreater(soft_biou_loss(disjoint, self.t, self.valid).item(), 0.99)

    def test_invalid_pixels_ignored(self):
        valid = self.valid.clone()
        valid[..., :, 32:] = 0
        junk = self.logits.clone()
        junk[..., :, 32:] = torch.randn_like(junk[..., :, 32:]) * 10      # garbage where invalid
        for fn in (soft_iou_loss, soft_biou_loss):
            self.assertAlmostEqual(fn(junk, self.t, valid).item(), fn(self.logits, self.t, valid).item(), places=6)

    def test_finite_gradients_including_empty_batch(self):
        for target in (self.t, torch.zeros_like(self.t)):
            for fn in (soft_iou_loss, soft_biou_loss):
                logits = torch.randn_like(target, requires_grad=True)
                fn(logits, target, self.valid).backward()
                self.assertTrue(torch.isfinite(logits.grad).all())
                self.assertLess(logits.grad.abs().max().item(), 1.0)


class NoHarm(unittest.TestCase):
    def setUp(self):
        self.target = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]])
        self.valid = torch.ones_like(self.target)
        self.prev = torch.tensor([[[[2.0, -1.0, -2.0, 1.0]]]])      # right, wrong, right, wrong

    def test_zero_when_nothing_gets_worse(self):
        self.assertEqual(float(no_harm_loss(self.prev, self.prev, self.target, self.valid)), 0.0)
        better = torch.tensor([[[[3.0, 2.0, -3.0, -2.0]]]])
        self.assertEqual(float(no_harm_loss(better, self.prev, self.target, self.valid)), 0.0)

    def test_gradient_only_on_pixels_made_worse(self):
        y = torch.tensor([[[[-1.0, 0.0, -2.0, 0.0]]]], requires_grad=True)   # pixel 0 flips right -> wrong
        loss = no_harm_loss(y, self.prev, self.target, self.valid)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        g = y.grad[0, 0, 0]
        self.assertLess(float(g[0]), 0.0)                          # push pixel 0 back up toward road
        self.assertTrue(torch.all(g[1:] == 0))                     # improved / unchanged pixels: no gradient
        self.assertIsNone(self.prev.grad)

    def test_invalid_pixels_ignored(self):
        worse = -self.prev
        valid = torch.zeros_like(self.target)
        self.assertEqual(float(no_harm_loss(worse, self.prev, self.target, valid)), 0.0)


class SegLossCompat(unittest.TestCase):
    def test_new_weights_default_off(self):
        torch.manual_seed(0)
        logits, t = torch.randn(2, 1, 32, 32), (torch.rand(2, 1, 32, 32) > 0.8).float()
        valid = torch.ones_like(t)
        old = seg_loss(logits, t, valid, 1.0, 1.0, 4.0, 0.2)
        self.assertEqual(seg_loss(logits, t, valid, 1.0, 1.0, 4.0, 0.2, 0.0, 0.0).item(), old.item())

    def test_new_weights_add_their_terms(self):
        torch.manual_seed(1)
        logits, t = torch.randn(2, 1, 32, 32), (torch.rand(2, 1, 32, 32) > 0.8).float()
        valid = torch.ones_like(t)
        base = seg_loss(logits, t, valid, 1.0, 0.0, 1.0, 0.0)              # plain BCE
        mixed = seg_loss(logits, t, valid, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5)
        expected = base + soft_iou_loss(logits, t, valid) + 0.5 * soft_biou_loss(logits, t, valid)
        self.assertAlmostEqual(mixed.item(), expected.item(), places=5)


    def test_road_free_batch_skips_iou_terms(self):
        # No road anywhere in the batch: the soft IoU terms would sit near 1 for a correct prediction,
        # so seg_loss leaves them out and the loss is plain BCE (+ the other terms).
        logits = torch.full((2, 1, 32, 32), -6.0)                          # confidently "no road": correct
        t, valid = torch.zeros(2, 1, 32, 32), torch.ones(2, 1, 32, 32)
        self.assertGreater(soft_iou_loss(logits, t, valid).item(), 0.5)      # the raw term misbehaves here
        bce = seg_loss(logits, t, valid, 1.0, 0.0, 1.0, 0.0)
        mixed = seg_loss(logits, t, valid, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0)
        self.assertAlmostEqual(mixed.item(), bce.item(), places=6)

if __name__ == "__main__":
    unittest.main()
