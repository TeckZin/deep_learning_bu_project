"""R3 maps.use (submission/maps.py, docs/experiments/DatedDevelopmentPlans/next_round_plan.md §3): fixed error maps of y_t as inputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import unittest

import torch
import torch.nn.functional as F

from submission.config import config_from_json, config_to_json, get_config
from submission.maps import N_MAPS, error_maps
from tests.test_carry_tokens import inputs, make, rollout


def road_with_gap():
    """Horizontal 6-px road across a 64x64 tile with a 4-px break at x = 30..33; as logits."""
    b = torch.zeros(1, 1, 64, 64)
    b[..., 29:35, 4:60] = 1
    b[..., :, 30:34] = 0
    return (2 * b - 1) * 5, b


def thin_ok(s):
    """No 2x2 block fully on: the skeleton is 1 px wide."""
    return F.avg_pool2d(s[None, None], 2, stride=1) < 1


class Maps(unittest.TestCase):
    def test_maps_on_a_broken_road(self):
        y, b = road_with_gap()
        m = error_maps(y)
        self.assertEqual(tuple(m.shape), (1, N_MAPS, 64, 64))
        skel, ends, gaps = m[0, 0], m[0, 1], m[0, 2]
        self.assertTrue(bool((skel <= b[0, 0]).all()))                       # skeleton inside the road
        self.assertGreater(skel.sum().item(), 30)
        self.assertLess(skel.sum().item(), 0.4 * b.sum().item())             # and thin
        self.assertEqual(ends[31, 26].item(), 1)                            # both ends at the break
        self.assertEqual(ends[31, 37].item(), 1)
        self.assertGreater(ends[29:35, 30:34].mean().item(), 0.3)            # widened into the gap
        self.assertTrue(bool((thin_ok(skel)).all()))                       # 1-px skeleton
        self.assertEqual(ends[:, 15:20].sum().item(), 0)                    # no end in the middle of a segment
        self.assertGreater(gaps[29:35, 30:34].mean().item(), 0.9)            # the gap itself
        self.assertEqual(gaps[:20].sum().item(), 0)                         # nothing far from the road
        self.assertTrue(bool((gaps * b[0, 0] == 0).all()))                  # gaps are background only

    def test_no_gradient(self):
        y = torch.randn(1, 1, 32, 32, requires_grad=True)
        self.assertFalse(error_maps(y).requires_grad)


class Model(unittest.TestCase):
    def test_presets_off_and_old_json(self):
        for name in ("attempt10", "attempt11", "attempt12", "attempt13"):
            self.assertFalse(get_config(name).maps.use)
        raw = json.loads(config_to_json(get_config("attempt11")))
        del raw["maps"]
        self.assertEqual(config_from_json(json.dumps(raw)), get_config("attempt11"))

    def test_zero_init_equals_base(self):
        """Base weights + zero map weights: exactly the base's rollout (the maps start unused)."""
        a11, cfg = make("attempt11")
        r3, _ = make("attempt11", "maps.use=true")
        self.assertEqual(r3.tok.tok_y.in_channels, 3 + N_MAPS)
        self.assertEqual(r3.head.stack[0].in_channels, a11.head.stack[0].in_channels + N_MAPS)
        self.assertEqual(r3.tok.tok_y.weight[:, -N_MAPS:].abs().sum().item(), 0)
        self.assertEqual(r3.head.stack[0].weight[:, -N_MAPS:].abs().sum().item(), 0)
        sd = a11.state_dict()
        for k in ("tok.tok_y.weight", "head.stack.0.weight"):
            sd[k] = F.pad(sd[k], (0, 0, 0, 0, 0, N_MAPS))
        r3.load_state_dict(sd)
        f, y = inputs(cfg)
        for a, b in zip(rollout(a11, f, y)[0], rollout(r3, f, y)[0]):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_maps_get_gradient_and_change_answer(self):
        r3, cfg = make("attempt11", "maps.use=true")
        r3.train()
        f, y = inputs(cfg)
        state = r3.initialize(f, y)
        for _ in range(2):
            state, y = r3.step(f, state, y)
        y.square().mean().backward()
        self.assertGreater(r3.tok.tok_y.weight.grad[:, -N_MAPS:].abs().sum().item(), 0)
        self.assertGreater(r3.head.stack[0].weight.grad[:, -N_MAPS:].abs().sum().item(), 0)

    def test_with_commit(self):
        r3, cfg = make("attempt13", "maps.use=true")
        self.assertEqual(r3.tok.tok_y.in_channels, 4 + N_MAPS)
        f, y = inputs(cfg)
        self.assertEqual(len(rollout(r3, f, y)[0]), 4)


if __name__ == "__main__":
    unittest.main()
