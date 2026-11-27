"""Phase 1: factorized policy 单元测试。

运行：
    venv\\Scripts\\python.exe -m unittest tests.test_policy -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

WB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WB / "runtime"))

from hk_rl.policy import (  # noqa: E402
    ACTION_DIM,
    FactorizedActorCritic,
    load_factorized,
)


class PolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = FactorizedActorCritic(368)
        self.state = torch.randn(2, 368)

    def test_act_shapes_and_ranges(self):
        action, log_prob, value = self.model.act(self.state)
        self.assertEqual(tuple(action.shape), (2, ACTION_DIM))
        self.assertEqual(tuple(log_prob.shape), (2,))
        self.assertEqual(tuple(value.shape), (2, 1))
        self.assertTrue(torch.all(action[:, 0] >= 0) and torch.all(action[:, 0] <= 2))
        self.assertTrue(torch.all(action[:, 1] >= 0) and torch.all(action[:, 1] <= 2))
        self.assertTrue(torch.all((action[:, 2:] == 0) | (action[:, 2:] == 1)))

    def test_evaluate_shapes(self):
        action, _, _ = self.model.act(self.state)
        log_prob, value, entropy = self.model.evaluate(self.state, action)
        self.assertEqual(tuple(log_prob.shape), (2,))
        self.assertEqual(tuple(value.shape), (2, 1))
        self.assertEqual(tuple(entropy.shape), (2,))
        self.assertTrue(torch.all(torch.isfinite(log_prob)))
        self.assertTrue(torch.all(entropy >= 0))

    def test_to_gamepad_mapping(self):
        # move=right(2), aim=up(1), jump=1, dash=0, attack=1, cast=0
        self.assertEqual(
            self.model.to_gamepad(torch.tensor([2.0, 1.0, 1.0, 0.0, 1.0, 0.0])),
            [4, 1, 5, 7],
        )
        # move=left(1), aim=down(2), cast=1
        self.assertEqual(
            self.model.to_gamepad(torch.tensor([1.0, 2.0, 0.0, 0.0, 0.0, 1.0])),
            [3, 2, 8],
        )
        # 不会产生 Idle(0) / 不会同时左右 / 不会同时上下
        for _ in range(20):
            action, _, _ = self.model.act(self.state[:1])
            active = self.model.to_gamepad(action.squeeze(0))
            self.assertNotIn(0, active)
            self.assertFalse(3 in active and 4 in active)
            self.assertFalse(1 in active and 2 in active)

    def test_warm_start_from_phase0_checkpoint(self):
        old = {
            "shared.0.weight": torch.randn(256, 368),
            "shared.0.bias": torch.randn(256),
            "shared.2.weight": torch.randn(256, 256),
            "shared.2.bias": torch.randn(256),
            "actor.0.weight": torch.randn(9, 256),
            "actor.0.bias": torch.randn(9),
            "critic.0.weight": torch.randn(1, 256),
            "critic.0.bias": torch.randn(1),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "HK_Model.pth"
            torch.save({"model_state_dict": old, "optimizer_state_dict": {}}, path)
            model = FactorizedActorCritic(368)
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            status = load_factorized(model, optimizer, path, "cpu")
            self.assertEqual(status, "warm_start")
            self.assertTrue(torch.equal(model.shared[0].weight, old["shared.0.weight"]))
            self.assertTrue(torch.equal(model.shared[2].weight, old["shared.2.weight"]))


if __name__ == "__main__":
    unittest.main()
