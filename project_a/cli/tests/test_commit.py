"""memory.commit / attempt13 (docs/experiments/DatedDevelopmentPlans/confidence_ordered_refinement.md, C1 + C2): pixels with |y_t| > tau
are committed after each step and never change again; the commit map c is an extra input of tok_y and the head."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import replace
import json
import unittest

import torch

from predict import predict_tensor
from submission.config import apply_overrides, config_from_json, config_to_json, get_config
from submission.image import packed_channels
from submission.model import build_refiner, commit_mask, detach_state, state_parts
from tests.test_carry_tokens import C_X, TinyBase
from train import unroll


def make(name="attempt13", *overrides, seed=0):
    cfg = apply_overrides(get_config(name), list(overrides))
    torch.manual_seed(seed)
    return build_refiner(C_X + packed_channels(cfg), cfg).eval(), cfg


def inputs(cfg, seed=1):
    torch.manual_seed(seed)
    f = torch.randn(2, C_X + packed_channels(cfg), 4, 4)
    y = torch.randn(2, 1, 64, 64) * 3
    return f, y


def randomize_head(model, seed=3):
    """The head's dy output is zero-initialized; give it weights so steps make large, varied updates."""
    torch.manual_seed(seed)
    with torch.no_grad():
        model.head.dy_out.weight.normal_(std=0.5)
        model.head.proj.weight.normal_(std=0.5)


def rollout(model, f, y, steps=4):
    ys, cs = [y], []
    with torch.no_grad():
        state = model.initialize(f, y)
        cs.append(commit_mask(state))
        for _ in range(steps):
            state, y = model.step(f, state, y)
            ys.append(y)
            cs.append(commit_mask(state))
    return ys, cs, state


class Config(unittest.TestCase):
    def test_attempt13_is_attempt11_plus_commit(self):
        a11, a13 = get_config("attempt11"), get_config("attempt13")
        self.assertTrue(a13.memory.commit and a13.memory.commit_input)
        self.assertEqual(a13.memory.commit_tau, 3.0)
        self.assertEqual(replace(a13, memory=replace(a13.memory, commit=False)), a11)

    def test_older_presets_off(self):
        for name in ("attempt6", "attempt7", "attempt10", "attempt11", "attempt12"):
            self.assertFalse(get_config(name).memory.commit)

    def test_old_config_json_loads_off(self):
        raw = json.loads(config_to_json(get_config("attempt11")))
        for key in ("commit", "commit_tau", "commit_input"):
            del raw["memory"][key]
        self.assertFalse(config_from_json(json.dumps(raw)).memory.commit)

    def test_slots_refiner_rejects_commit(self):
        with self.assertRaises(ValueError):
            build_refiner(C_X, apply_overrides(get_config("attempt7"), ["memory.commit=true"]))


class Checkpoint(unittest.TestCase):
    def test_commit_input_adds_one_channel(self):
        a11, cfg = make("attempt11")
        a13, _ = make("attempt13")
        self.assertEqual(set(a11.state_dict()), set(a13.state_dict()))              # same keys, wider inputs
        self.assertEqual(a13.tok.tok_y.in_channels, 4)
        self.assertEqual(a13.head.stack[0].in_channels, a11.head.stack[0].in_channels + 1)
        n11 = sum(p.numel() for p in a11.parameters())
        n13 = sum(p.numel() for p in a13.parameters())
        self.assertEqual(n13 - n11, cfg.d * cfg.patch ** 2 + cfg.head.hidden * 9)   # tok_y + first head conv
        self.assertEqual(sum(p.numel() for p in a13.core.parameters()),
                         sum(p.numel() for p in a11.core.parameters()))

    def test_commit_without_input_has_attempt11_shapes(self):
        a11, _ = make("attempt11")
        c1, _ = make("attempt13", "memory.commit_input=false")
        self.assertEqual({k: v.shape for k, v in a11.state_dict().items()},
                         {k: v.shape for k, v in c1.state_dict().items()})


class Behaviour(unittest.TestCase):
    def test_huge_tau_equals_attempt11(self):
        """Nothing ever committed and no commit input: exactly attempt11."""
        a11, cfg = make("attempt11")
        c1, _ = make("attempt13", "memory.commit_input=false", "memory.commit_tau=1e9")
        c1.load_state_dict(a11.state_dict())
        randomize_head(a11)
        randomize_head(c1)
        f, y = inputs(cfg)
        ys11, _, _ = rollout(a11, f, y)
        ys13, cs, _ = rollout(c1, f, y)
        for a, b in zip(ys11, ys13):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
        self.assertEqual(cs[-1].sum().item(), 0)

    def test_state_layout(self):
        model, cfg = make()
        f, y = inputs(cfg)
        with torch.no_grad():
            state = model.initialize(f, y)
        self.assertEqual(len(state), 3)
        z, h = state_parts(state)
        self.assertIsNone(h)
        c = commit_mask(state)
        self.assertEqual(tuple(c.shape), tuple(y.shape))
        self.assertEqual(c.sum().item(), 0)                                      # c_0 = 0: step 1 is free
        both, _ = make("attempt13", "memory.carry_tokens=true")
        with torch.no_grad():
            s = both.initialize(f, y)
        self.assertEqual(len(s), 3)
        self.assertIsNotNone(state_parts(s)[1])
        _, cs, s = rollout(both, f, y, steps=2)
        self.assertIsNotNone(state_parts(s)[1])

    def test_step1_free_then_committed_frozen(self):
        model, cfg = make()
        randomize_head(model)
        f, y = inputs(cfg)
        ys, cs, _ = rollout(model, f, y, steps=6)
        tau = cfg.memory.commit_tau
        confident0 = y.abs() > tau
        self.assertTrue((ys[1][confident0] != y[confident0]).any())             # H0-confident pixels may change
        for t in range(1, 7):
            prev = cs[t - 1] > 0.5
            self.assertTrue(torch.equal(ys[t][prev], ys[t - 1][prev]))           # committed: unchanged
            self.assertTrue((cs[t] >= cs[t - 1]).all())                         # c only grows
            expect = prev | (ys[t].abs() > tau)
            self.assertTrue(torch.equal(cs[t] > 0.5, expect))
        self.assertGreater(cs[1].mean().item(), 0)
        self.assertTrue(((ys[6] != ys[5]) & (cs[5] < 0.5)).any())               # uncommitted still move

    def test_commit_input_changes_the_answer(self):
        """C2: the commit map is read by tok_y and the head (on the uncommitted pixels too)."""
        model, cfg = make()
        randomize_head(model)
        torch.manual_seed(5)
        with torch.no_grad():
            model.tok.tok_y.weight[:, 3].normal_(std=0.5)
            model.head.stack[0].weight[:, -1].normal_(std=0.5)
        f, y = inputs(cfg)
        with torch.no_grad():
            z0, h0, c0 = model.initialize(f, y)
            c = torch.zeros_like(c0)
            c[..., :32, :] = 1                                                   # commit the top half
            _, a = model.step(f, (z0, h0, c0), y)
            _, b = model.step(f, (z0, h0, c), y)
        self.assertTrue(torch.equal(b[..., :32, :], y[..., :32, :]))
        self.assertFalse(torch.allclose(a[..., 32:, :], b[..., 32:, :]))       # bottom half sees c

    def test_prefix_consistent(self):
        model, cfg = make()
        randomize_head(model)
        f, y = inputs(cfg)
        ys4, _, _ = rollout(model, f, y, steps=4)
        ys2, _, _ = rollout(model, f, y, steps=2)
        torch.testing.assert_close(ys2[-1], ys4[2], rtol=0, atol=1e-6)

    def test_detach_state_with_none(self):
        z, c = torch.randn(1, 2, requires_grad=True), torch.zeros(1, 1)
        dz, dh, dc = detach_state((z, None, c))
        self.assertFalse(dz.requires_grad)
        self.assertIsNone(dh)


class Training(unittest.TestCase):
    def test_unroll_backward_with_warmup(self):
        model, cfg = make()
        randomize_head(model)
        model.train()
        f, y = inputs(cfg)
        outputs = unroll(model, f, y, steps=3, detach_y=True, warm=1)          # warm-up detaches the 3-tuple state
        sum(o.mean() for o in outputs).backward()
        self.assertGreater(model.tok.tok_y.weight.grad[:, 3].abs().sum().item(), 0)   # C2 channel trains

    def test_committed_pixels_get_zero_gradient(self):
        model, cfg = make()
        randomize_head(model)
        model.train()
        f, y = inputs(cfg)
        state = model.initialize(f, y)
        state, y1 = model.step(f, state, y)
        c1 = commit_mask(state)
        self.assertGreater(c1.sum().item(), 0)
        state, y2 = model.step(f, state, y1.detach())
        model.zero_grad()
        (y2 * c1).sum().backward()
        total = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertEqual(total, 0.0)                                             # committed: constant at step 2


class NoDetach(unittest.TestCase):
    """attempt13_nodetach (run B): detach_y false. y passes through committed pixels unchanged, so a later step's
    loss on a committed pixel flows back to the step that committed it; c itself never carries gradient."""

    def setUp(self):
        self.model, cfg = make()
        randomize_head(self.model)
        self.model.train()
        self.f, self.y = inputs(cfg)

    def grads(self):
        return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.model.parameters()]

    def test_committed_loss_reaches_committing_step(self):
        m, f = self.model, self.f
        state = m.initialize(f, self.y)
        state, y1 = m.step(f, state, self.y)
        c1 = commit_mask(state)
        self.assertGreater(c1.sum().item(), 0)
        self.assertFalse(c1.requires_grad)                                       # hard commit: no gradient via c
        _, y2 = m.step(f, state, y1)                                             # no detach
        m.zero_grad()
        (y2 * c1).sum().backward(retain_graph=True)
        later = self.grads()
        self.assertGreater(sum(g.abs().sum().item() for g in later), 0)
        m.zero_grad()
        (y1 * c1).sum().backward()                                               # same pixels, scored at step 1
        for a, b in zip(later, self.grads()):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)               # identical: y2 = y1 there

    def test_unroll_without_detach_backward(self):
        outputs = unroll(self.model, self.f, self.y, steps=3, detach_y=False)
        sum(o.mean() for o in outputs).backward()
        self.assertGreater(self.model.tok.tok_y.weight.grad[:, 3].abs().sum().item(), 0)

    def test_nodetach_experiment_file(self):
        path = Path(__file__).resolve().parents[1] / "experiments"
        a, b = (json.loads((path / n).read_text()) for n in ("attempt13.json", "attempt13_nodetach.json"))
        self.assertTrue(a["detach_y"])
        self.assertFalse(b["detach_y"])
        drop = ("comment", "run", "detach_y")
        self.assertEqual({k: v for k, v in a.items() if k not in drop}, {k: v for k, v in b.items() if k not in drop})


class StaffRunner(unittest.TestCase):
    def test_predict_tensor_with_commit_state(self):
        model, _ = make()
        image = torch.rand(1, 3, 64, 64)
        for ablation in ("none", "reset-state", "no-mask-feedback"):
            trace, calls = predict_tensor(TinyBase(), model, image, 4, ablation)
            self.assertEqual(calls, 4)
            self.assertEqual(len(trace), 5)


class History(unittest.TestCase):
    def test_commit_diagnostics_fit_history(self):
        """Regression (2026-12-06): attempt13 jobs crashed at the first history write, diag_commit_t* had no column."""
        import tempfile
        from train import DIAG_STEPS, history_columns, write_history
        columns = history_columns(4, ["core"])
        row = {"epoch": 0, **{f"diag_commit_t{t}": 0.97 for t in range(1, DIAG_STEPS + 1)}}
        with tempfile.TemporaryDirectory() as tmp:
            write_history(Path(tmp) / "history.csv", columns, [row])


if __name__ == "__main__":
    unittest.main()
