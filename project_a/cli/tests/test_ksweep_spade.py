"""diag/ksweep.py SPADE state ablation (spade_frozen, spade_off) on a tiny U-Net SPADE refiner."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diag"))
import unittest

import torch

from ksweep import image_override, run_steps
from tests.test_unet_spade import inputs, make, perturb


def close(a, b):
    return torch.allclose(a, b, atol=1e-6)


class KsweepSpade(unittest.TestCase):
    def setUp(self):
        self.model, cfg = make("image.cond=spade")
        self.f, self.y0 = inputs(cfg)

    def sweep(self, name, k=3):
        with torch.no_grad():
            return run_steps(self.model, self.f, self.y0, name, k)

    def test_plain_matches_manual_loop(self):
        perturb(self.model)
        with torch.no_grad():
            state, y, ys = self.model.initialize(self.f, self.y0), self.y0, [self.y0]
            for _ in range(3):
                state, y = self.model.step(self.f, state, y)
                ys.append(y)
        for a, b in zip(ys, self.sweep("plain")):
            self.assertTrue(close(a, b))

    def test_zero_film_all_equal_plain(self):
        plain = self.sweep("plain")                       # gamma = beta = 0 at init: SPADE is a no-op
        for name in ("spade_frozen", "spade_off"):
            for a, b in zip(plain, self.sweep(name)):
                self.assertTrue(close(a, b), name)

    def test_perturbed_film_changes_outputs(self):
        perturb(self.model)
        plain, frozen, off = self.sweep("plain"), self.sweep("spade_frozen"), self.sweep("spade_off")
        self.assertTrue(close(plain[1], frozen[1]))      # step 1 already uses (y0, z0)
        self.assertFalse(close(plain[2], frozen[2]))     # later steps differ
        self.assertFalse(close(plain[1], off[1]))        # conditioning removed from step 1 on

    def test_override_restored(self):
        perturb(self.model)
        cnn = self.model.image
        for name in ("spade_frozen", "spade_off"):
            with self.assertRaises(RuntimeError):
                with image_override(self.model, name, self.y0, None):
                    raise RuntimeError
            self.assertEqual(cnn.cond, "spade")
            self.assertNotIn("forward", vars(cnn))
        before = self.sweep("plain")
        self.sweep("spade_frozen"), self.sweep("spade_off")
        for a, b in zip(before, self.sweep("plain")):
            self.assertTrue(close(a, b))

    def test_requires_spade(self):
        model, cfg = make()
        f, y0 = inputs(cfg)
        with self.assertRaises(ValueError):
            run_steps(model, f, y0, "spade_off", 1)
        self.assertEqual(len(run_steps(model, f, y0, "reset", 2)), 3)


if __name__ == "__main__":
    unittest.main()
