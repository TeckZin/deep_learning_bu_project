"""Gradient-conflict logging (--log-grad-cos): seg_terms, module groups, and the cosine itself."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch
from torch import nn

from losses import seg_loss, seg_terms
from train import COS_GROUPS, build_parser, grad_cosines, grad_group, history_columns


class Tiny(nn.Module):
    """Parameter names like the refiner's: core.* (topology), image.* (pixel), tok.* (shared)."""
    def __init__(self):
        super().__init__()
        self.core = nn.Linear(4, 4)
        self.image = nn.Linear(4, 4)
        self.tok = nn.Linear(4, 4)

    def forward(self, x):
        return self.core(x).sum(), self.image(x).sum(), self.tok(x).sum()


def flat_grad(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(q)).flatten() for g, q in zip(gs, params)])


class SegTermsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(2, 1, 32, 32)
        self.t = (torch.rand(2, 1, 32, 32) > 0.8).float()
        self.valid = torch.ones_like(self.t)

    def test_terms_add_up_to_seg_loss(self):
        for w in [(1.0, 1.0, 4.0, 0.2, 0.0, 0.0), (1.0, 0.0, 1.0, 0.2, 0.25, 0.25), (1.0, 0.0, 1.0, 0.0, 0.0, 0.0)]:
            terms = seg_terms(self.logits, self.t, self.valid, *w)
            total = sum(v for v in terms.values() if v is not None)
            self.assertAlmostEqual(total.item(), seg_loss(self.logits, self.t, self.valid, *w).item(), places=5, msg=w)

    def test_switched_off_terms_are_none(self):
        terms = seg_terms(self.logits, self.t, self.valid, 1.0, 1.0, 4.0, 0.0, 0.0, 0.0)
        self.assertIsNone(terms["topo"])
        self.assertIsNone(terms["pix"])
        empty = torch.zeros_like(self.t)                    # no road: the IoU terms are skipped, as in seg_loss
        self.assertIsNone(seg_terms(self.logits, empty, self.valid, 1.0, 0.0, 1.0, 0.2, 1.0, 1.0)["pix"])


class GradCosTests(unittest.TestCase):
    def test_groups_follow_the_routing_prefixes(self):
        self.assertEqual(grad_group("core.layers.0.attn.weight"), "topology")
        self.assertEqual(grad_group("head.proj.weight"), "topology")
        self.assertEqual(grad_group("head.stack.0.weight"), "pixel")
        self.assertEqual(grad_group("image.net.0.weight"), "pixel")
        self.assertEqual(grad_group("head.z_out.weight"), "shared")
        self.assertEqual(grad_group("tok.tok_x.0.weight"), "shared")
        self.assertEqual(grad_group("coreish.weight"), "shared")          # prefix matched on "." boundaries

    def test_cosine_matches_a_manual_computation(self):
        torch.manual_seed(1)
        m = Tiny()
        x = torch.randn(3, 4)
        c, i, t = m(x)
        a = (c * 2 + i + t * 3) ** 2                      # two different losses touching all three groups
        b = (c - i * 4 + t) ** 2
        got = grad_cosines(m, a, b)
        named = list(m.named_parameters())
        for group in COS_GROUPS:
            params = [q for n, q in named if group == "all" or grad_group(n) == group]
            ga, gb = flat_grad(a, params), flat_grad(b, params)
            expected = torch.dot(ga, gb) / (ga.norm() * gb.norm())
            self.assertAlmostEqual(got[group], expected.item(), places=5, msg=group)

    def test_same_and_opposite_losses(self):
        m = Tiny()
        c, i, t = m(torch.randn(3, 4))
        loss = (c + i + t) ** 2
        self.assertAlmostEqual(grad_cosines(m, loss, loss)["all"], 1.0, places=5)
        self.assertAlmostEqual(grad_cosines(m, loss, -loss)["all"], -1.0, places=5)

    def test_group_without_gradient_is_none(self):
        m = Tiny()
        c, i, t = m(torch.randn(3, 4))
        got = grad_cosines(m, c ** 2, c ** 2 + i)          # nothing reaches tok ("shared") in either loss
        self.assertIsNone(got["shared"])
        self.assertAlmostEqual(got["topology"], 1.0, places=5)

    def test_backward_still_works_after_logging(self):
        m = Tiny()
        c, i, t = m(torch.randn(3, 4))
        a, b = c ** 2, (i + t) ** 2
        grad_cosines(m, a, b)
        (a + b).backward()                                 # the graph was retained for the normal backward
        self.assertTrue(all(q.grad is not None for q in m.parameters()))


class FlagAndHistoryTests(unittest.TestCase):
    def test_flag_and_columns(self):
        self.assertEqual(build_parser().parse_args([]).log_grad_cos, 0)
        self.assertEqual(build_parser().parse_args(["--log-grad-cos", "50"]).log_grad_cos, 50)
        columns = history_columns(4, ["core", "head"])
        self.assertTrue(all(f"cos_topo_pix_{g}" in columns for g in COS_GROUPS))


if __name__ == "__main__":
    unittest.main()
