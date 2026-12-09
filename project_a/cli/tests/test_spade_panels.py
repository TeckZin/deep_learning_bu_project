"""diag/spade_panels.py on a tiny U-Net SPADE refiner: modes, U-Net change maps, panel layout."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diag"))
import unittest

import numpy as np
import torch

from examples import TILE
from spade_panels import MODES, edge_change, panel, run_modes
from tests.test_unet_spade import inputs, make, perturb


class SpadePanels(unittest.TestCase):
    def setUp(self):
        self.model, cfg = make("image.cond=spade")
        self.f, self.y0 = inputs(cfg)

    def run_all(self):
        with torch.no_grad():
            return run_modes(self.model, self.f, self.y0, kmax=4)

    def test_modes_and_edges(self):
        perturb(self.model)
        outs, edges = self.run_all()
        self.assertEqual(set(outs), set(MODES))
        self.assertTrue(all(len(v) == 5 for v in outs.values()))
        self.assertEqual(len(edges), 4)                             # one E per plain step, hook removed after
        self.assertEqual(len(self.model.image._forward_hooks), 0)
        self.assertGreater(edge_change(edges, 4)[1], 0)             # the state changes E
        self.assertTrue(torch.allclose(outs["plain"][1], outs["spade_frozen"][1], atol=1e-6))

    def test_zero_film_edges_constant(self):
        _, edges = self.run_all()                                   # gamma = beta = 0: E ignores the state
        self.assertLess(edge_change(edges, 4)[1], 1e-4)

    def test_panel_layout(self):
        perturb(self.model)
        outs, edges = self.run_all()
        H, W = self.y0.shape[-2:]
        image = torch.rand(1, 3, H, W)
        labels = np.random.default_rng(0).integers(0, 8, (H, W))
        im, row = panel("rural/1", image, labels, outs, edges)
        self.assertEqual(im.size, (4 * TILE, 34 + 5 * (TILE + 22)))
        self.assertEqual(row["id"], "rural/1")
        self.assertIn("q_spade_off_k4", row)


if __name__ == "__main__":
    unittest.main()
