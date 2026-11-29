"""y0 damage for training: the grid kind (attempt8-10) vs the off-grid kind (--y0-aug-kind offgrid)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import random
import unittest

import torch

from data import OFFGRID_KINDS, degrade_logits, degrade_logits_offgrid, offgrid_damage
from train import build_parser

P = 16


def road_tile(size=128, seed=0):
    """Smooth logits plus a road target: one vertical and one diagonal road, about 10 px wide."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    road = ((xx - 50).abs() < 5) | ((xx - yy - 10).abs() < 7)
    target = road.float()[None, None]
    logits = torch.where(road, 4.0, -4.0)[None, None] + 0.3 * torch.randn(1, 1, size, size, generator=g)
    return logits, target


def edge_vs_inside(change):
    """Mean |difference between neighbouring pixels| of a change map, across 16-px block edges / inside."""
    total = {True: 0.0, False: 0.0}
    count = {True: 0, False: 0}
    for d, n in ((change.diff(dim=-2).abs(), change.shape[-2]), (change.diff(dim=-1).abs(), change.shape[-1])):
        across = (torch.arange(n - 1) % P) == P - 1
        across = across[:, None] if d.shape[-2] == n - 1 else across[None, :]
        across = across.expand_as(d[0, 0])
        for flag in (True, False):
            total[flag] += float(d[..., across == flag].sum())
            count[flag] += int((across == flag).sum()) * d.shape[0]
    return (total[True] / count[True]) / (total[False] / count[False])


class OffGridTests(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        torch.manual_seed(0)

    def test_grid_damage_is_on_the_grid_and_offgrid_is_not(self):
        # Average over many damaged tiles: the grid kind changes whole patch cells, so the change map steps
        # at block edges; the off-grid kinds change regions at any position, so edges look like the inside.
        logits, target = road_tile()
        batch = logits.repeat(400, 1, 1, 1)
        targets = target.repeat(400, 1, 1, 1)
        grid = degrade_logits(batch, 1.0, P) - batch
        off = degrade_logits_offgrid(batch, 1.0, P, targets) - batch
        self.assertGreater(edge_vs_inside(grid), 2.0)          # the test can see a grid
        self.assertLess(edge_vs_inside(off), 1.25)             # off-grid damage has none

    def test_each_kind_changes_the_tile_and_keeps_its_shape(self):
        logits, target = road_tile()
        for kind in OFFGRID_KINDS:
            out = offgrid_damage(logits, kind, P, target)
            self.assertEqual(out.shape, logits.shape, kind)
            self.assertTrue(bool(torch.isfinite(out).all()), kind)
            self.assertGreater(float((out - logits).abs().max()), 1e-3, kind)

    def test_gaps_remove_road_on_the_true_road(self):
        logits, target = road_tile()
        for _ in range(20):
            out = offgrid_damage(logits, "gaps", P, target)
            changed = (out - logits).abs() > 1e-6
            self.assertTrue(bool(changed.any()))
            self.assertTrue(bool((out[changed] <= 0).all()))   # gaps only ever say "not road"
            # every gap is a disc centred on a road pixel, so it overlaps the road
            self.assertGreater(float((changed & (target > 0.5)).sum()), 0)

    def test_strokes_add_road_only_off_the_true_road(self):
        logits, target = road_tile()
        for _ in range(20):
            out = offgrid_damage(logits, "strokes", P, target)
            changed = (out - logits).abs() > 1e-6
            if not changed.any():                               # a stroke can fall entirely on the road
                continue
            self.assertTrue(bool((target[changed] < 0.5).all()))
            self.assertTrue(bool((out[changed] > 0).all()))

    def test_inputs_untouched_probability_respected(self):
        logits, target = road_tile()
        batch, before = logits.repeat(8, 1, 1, 1), logits.repeat(8, 1, 1, 1).clone()
        self.assertIs(degrade_logits_offgrid(batch, 0.0, P, target.repeat(8, 1, 1, 1)), batch)
        degrade_logits_offgrid(batch, 1.0, P, target.repeat(8, 1, 1, 1))
        torch.testing.assert_close(batch, before)            # the function returns a copy

    def test_without_target_skips_road_kinds(self):
        logits, _ = road_tile()
        out = degrade_logits_offgrid(logits.repeat(20, 1, 1, 1), 1.0, P, None)
        self.assertEqual(out.shape, (20, 1, 128, 128))

    def test_flag_default_and_choice(self):
        p = build_parser()
        self.assertEqual(p.parse_args([]).y0_aug_kind, "grid")
        self.assertEqual(p.parse_args(["--y0-aug-kind", "offgrid"]).y0_aug_kind, "offgrid")
        with self.assertRaises(SystemExit):
            p.parse_args(["--y0-aug-kind", "random"])


if __name__ == "__main__":
    unittest.main()
