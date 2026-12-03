"""y0 damage for training: the grid kind (attempt8-10) vs the off-grid kind (--y0-aug-kind offgrid)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import random
import unittest

import torch

from data import ALL_KINDS, OFFGRID_KINDS, degrade_logits, degrade_logits_offgrid, offgrid_damage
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


class EdgeShiftAndStrengthTests(unittest.TestCase):
    """Track K2: dilate/erode kinds and the damage-strength blend (--offgrid-kinds, --damage-strength)."""

    def setUp(self):
        random.seed(0)
        torch.manual_seed(0)

    def test_dilate_only_grows_road_and_erode_only_shrinks_it(self):
        logits, target = road_tile()
        road = int((logits > 0).sum())
        for _ in range(10):
            grown = offgrid_damage(logits, "dilate", P, target)
            shrunk = offgrid_damage(logits, "erode", P, target)
            self.assertTrue(bool((grown >= logits - 1e-6).all()))       # a max-pool blend never lowers a logit
            self.assertTrue(bool((shrunk <= logits + 1e-6).all()))
            self.assertGreater(int((grown > 0).sum()), road)
            self.assertLess(int((shrunk > 0).sum()), road)

    def test_edge_shift_is_a_few_pixels(self):
        # Road pixels added by dilate lie within 4 px of the original road (r <= 4).
        logits, target = road_tile()
        for _ in range(10):
            added = (offgrid_damage(logits, "dilate", P, target) > 0) & (logits <= 0)
            near = torch.nn.functional.max_pool2d((logits > 0).float(), 9, stride=1, padding=4) > 0
            self.assertTrue(bool((~added | near).all()))

    def test_default_kinds_and_strength_are_unchanged(self):
        logits, target = road_tile()
        batch, targets = logits.repeat(16, 1, 1, 1), target.repeat(16, 1, 1, 1)
        random.seed(1); torch.manual_seed(1)
        a = degrade_logits_offgrid(batch, 0.7, P, targets)
        random.seed(1); torch.manual_seed(1)
        b = degrade_logits_offgrid(batch, 0.7, P, targets, kinds=OFFGRID_KINDS, strength=(1.0, 1.0))
        torch.testing.assert_close(a, b)                                  # same RNG stream, same damage
        self.assertNotIn("dilate", OFFGRID_KINDS)                         # B0's mix does not include K2 kinds

    def test_strength_blends_between_input_and_full_damage(self):
        # One tile per call (the blend draws s after the damage, so in a batch later tiles see a shifted stream).
        logits, target = road_tile()
        for seed in range(6):
            random.seed(seed); torch.manual_seed(seed)
            full = degrade_logits_offgrid(logits, 1.0, P, target)
            random.seed(seed); torch.manual_seed(seed)
            half = degrade_logits_offgrid(logits, 1.0, P, target, strength=(0.5, 0.5))
            torch.testing.assert_close(half, logits + 0.5 * (full - logits))
            none = degrade_logits_offgrid(logits, 1.0, P, target, strength=(0.0, 0.0))
            torch.testing.assert_close(none, logits)

    def test_kind_selection_and_errors(self):
        logits, target = road_tile()
        out = degrade_logits_offgrid(logits.repeat(4, 1, 1, 1), 1.0, P, target.repeat(4, 1, 1, 1),
                                     kinds=("dilate", "erode"))
        self.assertEqual(out.shape, (4, 1, 128, 128))
        with self.assertRaises(ValueError):
            degrade_logits_offgrid(logits, 1.0, P, target, kinds=("smudge",))
        # without a target, road-only kinds fall back to 'unsure'
        out = degrade_logits_offgrid(logits.repeat(3, 1, 1, 1), 1.0, P, None, kinds=("gaps",))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_flags(self):
        p = build_parser()
        args = p.parse_args([])
        self.assertIsNone(args.offgrid_kinds)                             # None: matches run.json of older runs
        self.assertIsNone(args.damage_strength)
        args = p.parse_args(["--offgrid-kinds", "coarse,unsure,flip,gaps,strokes,temp,dilate,erode",
                             "--damage-strength", "0.25,1"])
        self.assertEqual(args.offgrid_kinds, ALL_KINDS)
        self.assertEqual(args.damage_strength, (0.25, 1.0))
        self.assertEqual(p.parse_args(["--damage-strength", "0.5"]).damage_strength, (0.5, 0.5))
        for bad in (["--offgrid-kinds", "dilate,smudge"], ["--damage-strength", "1,0.5"],
                    ["--damage-strength", "-1,1"], ["--damage-strength", "x"]):
            with self.assertRaises(SystemExit):
                p.parse_args(bad)


if __name__ == "__main__":
    unittest.main()
