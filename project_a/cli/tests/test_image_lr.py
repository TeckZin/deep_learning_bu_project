"""--image-lr-mult (docs/experiments/DatedDevelopmentPlans/next_round_plan.md): separate learning rate for the image CNN."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch

from tests.test_image_trunk import make
from train import param_groups


def ids(params):
    return {id(q) for q in params}


class ImageLR(unittest.TestCase):
    def test_mult_1_is_original_two_groups(self):
        model, _ = make("attempt11")
        groups = param_groups(model, 3e-4, 0.05, 1.0)
        decay = [q for n, q in model.named_parameters() if q.ndim >= 2 and "queries" not in n]
        no_decay = [q for n, q in model.named_parameters() if q.ndim < 2 or "queries" in n]
        self.assertEqual(len(groups), 2)
        self.assertEqual([id(q) for q in groups[0]["params"]], [id(q) for q in decay])
        self.assertEqual([id(q) for q in groups[1]["params"]], [id(q) for q in no_decay])
        self.assertEqual([g["weight_decay"] for g in groups], [0.05, 0.0])
        self.assertEqual([g["lr"] for g in groups], [3e-4, 3e-4])

    def test_mult_splits_image_only(self):
        for over in ((), ("image.trunk=unet", "image.trunk_channels=16,32,48,64")):
            model, _ = make("attempt11", *over)
            groups = param_groups(model, 3e-4, 0.05, 3.0)
            self.assertEqual(len(groups), 4)
            img = ids(q for n, q in model.named_parameters() if n.startswith("image."))
            self.assertEqual(ids(groups[2]["params"]) | ids(groups[3]["params"]), img)
            self.assertFalse(img & (ids(groups[0]["params"]) | ids(groups[1]["params"])))
            self.assertEqual(sum(len(g["params"]) for g in groups), len(list(model.parameters())))
            self.assertAlmostEqual(groups[0]["lr"], 3e-4)
            self.assertAlmostEqual(groups[2]["lr"], 9e-4)
            self.assertAlmostEqual(groups[3]["lr"], 9e-4)
            self.assertEqual([g["weight_decay"] for g in groups], [0.05, 0.0, 0.05, 0.0])

    def test_schedule_keeps_ratio(self):
        model, _ = make("attempt11")
        opt = torch.optim.AdamW(param_groups(model, 3e-4, 0.05, 3.0), lr=3e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 0.5 / (1 + it))
        for _ in range(3):
            opt.step()
            sched.step()
            lrs = sched.get_last_lr()
            self.assertAlmostEqual(lrs[2] / lrs[0], 3.0)
            self.assertAlmostEqual(lrs[3] / lrs[1], 3.0)


if __name__ == "__main__":
    unittest.main()
