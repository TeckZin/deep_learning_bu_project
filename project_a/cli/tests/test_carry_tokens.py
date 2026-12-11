"""memory.carry_tokens / attempt12 (docs/experiments/DatedDevelopmentPlans/loop_architecture_review.md, A1): the core's output tokens are
carried between steps as part of the state, state = (z, h)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import replace
import json
import unittest

import torch
from torch.nn import functional as F

from predict import predict_tensor
from submission.config import apply_overrides, config_from_json, config_to_json, get_config
from submission.image import pack_image, packed_channels
from submission.model import build_refiner, detach_state, state_parts
from train import unroll

C_X = 8
CARRY_PARAMS = 2 * 256 + 256 * 256 + 256           # LayerNorm(d) + Linear(d, d)


def make(name="attempt12", *overrides, seed=0):
    cfg = apply_overrides(get_config(name), list(overrides))
    torch.manual_seed(seed)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


def inputs(cfg, seed=1):
    torch.manual_seed(seed)
    f = torch.randn(2, C_X + packed_channels(cfg), 4, 4)
    y = torch.randn(2, 1, 64, 64) * 3
    return f, y


def rollout(model, f, y, steps=4):
    ys = []
    with torch.no_grad():
        state = model.initialize(f, y)
        for _ in range(steps):
            state, y = model.step(f, state, y)
            ys.append(y)
    return ys, state


def randomize_carry(model, seed=3):
    torch.manual_seed(seed)
    with torch.no_grad():
        model.carry[1].weight.normal_(std=0.05)
        model.carry[1].bias.normal_(std=0.05)


class Config(unittest.TestCase):
    def test_attempt12_is_attempt11_plus_carry(self):
        a11, a12 = get_config("attempt11"), get_config("attempt12")
        self.assertFalse(a11.memory.carry_tokens)
        self.assertTrue(a12.memory.carry_tokens)
        self.assertEqual(replace(a12, memory=replace(a12.memory, carry_tokens=False)), a11)

    def test_older_presets_off(self):
        for name in ("attempt6", "attempt7", "attempt10", "attempt11"):
            self.assertFalse(get_config(name).memory.carry_tokens)

    def test_old_config_json_loads_off(self):
        raw = json.loads(config_to_json(get_config("attempt11")))
        del raw["memory"]["carry_tokens"]
        self.assertFalse(config_from_json(json.dumps(raw)).memory.carry_tokens)

    def test_slots_refiner_rejects_carry(self):
        cfg = apply_overrides(get_config("attempt7"), ["memory.carry_tokens=true"])
        with self.assertRaises(ValueError):
            build_refiner(C_X, cfg)


class Checkpoint(unittest.TestCase):
    def test_attempt11_keys_unchanged(self):
        a11, _ = make("attempt11")
        self.assertIsNone(a11.carry)
        self.assertFalse(any(k.startswith("carry.") for k in a11.state_dict()))

    def test_attempt12_adds_only_carry(self):
        a11, _ = make("attempt11")
        a12, _ = make("attempt12")
        k11, k12 = set(a11.state_dict()), set(a12.state_dict())
        self.assertTrue(k11 <= k12)
        self.assertTrue(all(k.startswith("carry.") for k in k12 - k11))
        n11 = sum(p.numel() for p in a11.parameters())
        n12 = sum(p.numel() for p in a12.parameters())
        self.assertEqual(n12 - n11, CARRY_PARAMS)
        self.assertEqual(sum(p.numel() for p in a12.core.parameters()),
                         sum(p.numel() for p in a11.core.parameters()))     # outside the core cap


class Behaviour(unittest.TestCase):
    def test_zero_init_equals_attempt11(self):
        """With the carry Linear at its zero init, attempt12 computes exactly what attempt11 does."""
        a11, cfg = make("attempt11")
        a12, _ = make("attempt12")
        missing, unexpected = a12.load_state_dict(a11.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(all(k.startswith("carry.") for k in missing))
        f, y = inputs(cfg)
        ys11, _ = rollout(a11, f, y)
        ys12, _ = rollout(a12, f, y)
        for a, b in zip(ys11, ys12):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)

    def test_state_shapes(self):
        model, cfg = make()
        f, y = inputs(cfg)
        with torch.no_grad():
            state = model.initialize(f, y)
        z, h = state_parts(state)
        self.assertEqual(tuple(h.shape), (2, cfg.d, 4, 4))
        self.assertTrue(torch.equal(h, torch.zeros_like(h)))                  # h_0 = 0
        _, state = rollout(model, f, y, steps=2)
        z, h = state_parts(state)
        self.assertEqual(tuple(z.shape), (2, cfg.memory.channels, 16, 16))
        self.assertEqual(h.dtype, torch.float32)
        self.assertFalse(torch.equal(h, torch.zeros_like(h)))

    def test_carried_tokens_change_the_answer(self):
        model, cfg = make()
        randomize_carry(model)
        f, y = inputs(cfg)
        with torch.no_grad():
            state = model.initialize(f, y)
            state, y1 = model.step(f, state, y)
            z1, h1 = state
            _, y2 = model.step(f, (z1, h1), y1)
            _, y2_no_h = model.step(f, (z1, torch.zeros_like(h1)), y1)
        self.assertFalse(torch.allclose(y2, y2_no_h))

    def test_prefix_consistent(self):
        model, cfg = make()
        randomize_carry(model)
        f, y = inputs(cfg)
        ys4, _ = rollout(model, f, y, steps=4)
        ys2, _ = rollout(model, f, y, steps=2)
        torch.testing.assert_close(ys2[-1], ys4[1], rtol=0, atol=1e-6)

    def test_state_helpers(self):
        z, h = torch.randn(1, 2, requires_grad=True), torch.randn(1, 3, requires_grad=True)
        self.assertIsNone(state_parts(z)[1])
        dz, dh = detach_state((z, h))
        self.assertFalse(dz.requires_grad or dh.requires_grad)
        self.assertFalse(detach_state(z).requires_grad)


class Training(unittest.TestCase):
    def test_unroll_backward_reaches_carry(self):
        model, cfg = make()
        model.train()
        f, y = inputs(cfg)
        outputs = unroll(model, f, y, steps=3, detach_y=True, warm=1)          # warm-up detaches the tuple state
        sum(o.mean() for o in outputs).backward()
        grad = model.carry[1].weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum().item(), 0)                        # h path trains from zero init


class TinyBase(torch.nn.Module):
    """Deterministic stand-in for the frozen encoder + H0, with the image packed into f."""

    def forward(self, image):
        feats = F.avg_pool2d(image, 16).repeat(1, 3, 1, 1)[:, :C_X]
        logits = (image.mean(1, keepdim=True) - 0.5) * 6
        return pack_image(feats, image, 16), logits


class StaffRunner(unittest.TestCase):
    def test_predict_tensor_with_tuple_state(self):
        model, _ = make()
        randomize_carry(model)
        image = torch.rand(1, 3, 64, 64)
        for ablation in ("none", "reset-state", "no-mask-feedback"):
            trace, calls = predict_tensor(TinyBase(), model, image, 4, ablation)
            self.assertEqual(calls, 4)                                       # one core call per step
            self.assertEqual(len(trace), 5)


if __name__ == "__main__":
    unittest.main()
