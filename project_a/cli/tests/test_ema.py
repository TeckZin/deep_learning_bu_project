"""--ema-decay (T1, docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md): EMA weights for tracking only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest

import torch
from safetensors.torch import load_file

from train import ema_cells, history_columns, main, make_ema, update_ema


class EmaMath(unittest.TestCase):
    def test_update(self):
        model = torch.nn.Linear(2, 1)
        ema = make_ema(model)
        self.assertFalse(any(p.requires_grad for p in ema.parameters()))
        with torch.no_grad():
            model.weight.add_(1.0)
        before = ema.weight.clone()
        update_ema(ema, model, 0.999, updates=10**6)                 # warm-up over: d = 0.999
        torch.testing.assert_close(ema.weight, before + 0.001 * (model.weight - before))
        update_ema(ema, model, 0.999, updates=0)                     # first update: d = 0.1
        self.assertTrue(torch.allclose(ema.weight, model.weight, atol=0.2))


class EmaHistory(unittest.TestCase):
    def test_cells_have_columns(self):
        s = {"quality": 0.5, "road_iou": 0.5, "cldice": 0.5, "boundary_iou": 0.5}
        cells = ema_cells({k: s for k in (1, 2, 4)}, {4: s})
        cells["val_ema_score"] = 50.0
        self.assertEqual(len(cells), 14)
        self.assertTrue(set(cells) <= set(history_columns(4, ["core"])))


class TrackingOnly(unittest.TestCase):
    def train(self, out, *extra):
        main(["--config", "experiments/attempt12.json", "--val-fold", "1", "--demo", "--epochs", "1",
              "--batch-size", "2", "--crop", "64", "--device", "cpu", "--workers", "0",
              "--output", str(out / "refiner.safetensors"), *extra])
        return load_file(str(out / "refiner.safetensors"))

    def test_raw_weights_identical_with_ema(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.train(Path(tmp) / "plain")
            b = self.train(Path(tmp) / "ema", "--ema-decay", "0.999")
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)


if __name__ == "__main__":
    unittest.main()
