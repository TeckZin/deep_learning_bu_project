"""--image-aux-weight (docs/experiments/image_aux_loss.md): training-only linear probe on the image CNN's output E."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
from types import SimpleNamespace

import torch

from losses import seg_loss
from tests.test_carry_tokens import inputs, make
from train import ImageAux, aux_weight, build_parser, make_ema, unroll


def attached(*over):
    model, cfg = make("attempt11", *over)
    model.train()
    aux = ImageAux(cfg.image.hidden)
    aux.attach(model)
    return model, cfg, aux


class Capture(unittest.TestCase):
    def test_keeps_first_grad_step_E(self):
        for over in ((), ("image.trunk=unet", "image.trunk_channels=16,32,48,64"), ("image.cond=spade",)):
            model, cfg, aux = attached(*over)
            f, y = inputs(cfg)
            seen = []
            model.image.register_forward_hook(lambda m, i, o: seen.append(o))
            aux.reset()
            unroll(model, f, y, 4)
            self.assertEqual(len(seen), 4)                       # E is recomputed every step
            self.assertIs(aux.edges, seen[0])                    # the probe keeps step 1's E
            self.assertEqual(tuple(aux.edges.shape), (2, cfg.image.hidden, 64, 64))
            self.assertEqual(tuple(aux.logits().shape), (2, 1, 64, 64))
            self.assertIsNone(aux.edges)                         # logits() clears it

    def test_skips_nograd_warmup(self):
        model, cfg, aux = attached("image.cond=spade")           # E differs per step: the choice is visible
        f, y = inputs(cfg)
        seen = []
        model.image.register_forward_hook(lambda m, i, o: seen.append((o, torch.is_grad_enabled())))
        aux.reset()
        unroll(model, f, y, 2, warm=2)
        self.assertEqual([g for _, g in seen], [False, False, True, True])
        self.assertIs(aux.edges, seen[2][0])

    def test_nothing_under_no_grad(self):
        model, cfg, aux = attached()
        f, y = inputs(cfg)
        with torch.no_grad():
            unroll(model, f, y, 4)
        self.assertIsNone(aux.logits())

    def test_ema_copy_has_no_hook(self):
        model, cfg = make("attempt11")
        ema = make_ema(model)                                    # train.py order: EMA first, then attach
        aux = ImageAux(cfg.image.hidden)
        aux.attach(model)
        f, y = inputs(cfg)
        with torch.enable_grad():
            unroll(ema, f, y, 1)
        self.assertIsNone(aux.edges)


class Gradients(unittest.TestCase):
    def test_aux_loss_reaches_only_image_and_head(self):
        model, cfg, aux = attached()
        f, y = inputs(cfg)
        target = (torch.rand(2, 1, 64, 64) > 0.7).float()
        valid = torch.ones_like(target)
        aux.reset()
        unroll(model, f, y, 4)
        seg_loss(aux.logits(), target, valid, 1.0, 0.0, 4.0).backward()
        self.assertIsNotNone(aux.head.weight.grad)
        img = [q.grad for n, q in model.named_parameters() if n.startswith("image.")]
        self.assertTrue(all(g is not None for g in img) and sum(g.abs().sum() for g in img) > 0)
        other = [n for n, q in model.named_parameters() if not n.startswith("image.") and q.grad is not None]
        self.assertEqual(other, [])


class Settings(unittest.TestCase):
    def test_defaults_off(self):
        args = build_parser().parse_args(["--demo"])
        self.assertEqual(args.image_aux_weight, 0.0)
        self.assertEqual(args.image_aux_fade, 0)

    def test_fade(self):
        a = SimpleNamespace(image_aux_weight=0.2, image_aux_fade=40)
        self.assertAlmostEqual(aux_weight(a, 0), 0.2)
        self.assertAlmostEqual(aux_weight(a, 20), 0.1)
        self.assertEqual(aux_weight(a, 40), 0.0)
        self.assertEqual(aux_weight(a, 79), 0.0)
        self.assertAlmostEqual(aux_weight(SimpleNamespace(image_aux_weight=0.2, image_aux_fade=0), 79), 0.2)

    def test_model_keys_unchanged(self):
        model, _, _ = attached()
        self.assertFalse(any("aux" in k for k in model.state_dict()))


if __name__ == "__main__":
    unittest.main()
