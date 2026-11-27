"""场景/维度守卫的单元测试。

运行：
    venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

WB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WB / "runtime"))

from hk_rl.scene_guard import describe_scene, is_target_state  # noqa: E402

HASH = 423158243
AMOUNT = 77


def state(**overrides):
    base = {
        "bossScene": HASH,
        "bossStateAmount": AMOUNT,
        "bossHp": 500,
        "hp": 5,
    }
    base.update(overrides)
    return base


class SceneGuardTest(unittest.TestCase):
    def test_correct_state_is_target(self):
        self.assertTrue(is_target_state(state(), HASH, AMOUNT))

    def test_wrong_scene_is_rejected(self):
        self.assertFalse(is_target_state(state(bossScene=111111111), HASH, AMOUNT))

    def test_wrong_state_amount_is_rejected(self):
        self.assertFalse(is_target_state(state(bossStateAmount=70), HASH, AMOUNT))

    def test_missing_or_none_state_is_rejected(self):
        self.assertFalse(is_target_state(None, HASH, AMOUNT))
        self.assertFalse(is_target_state({}, HASH, AMOUNT))

    def test_string_values_are_accepted(self):
        self.assertTrue(is_target_state(state(bossScene=str(HASH), bossStateAmount=str(AMOUNT)), HASH, AMOUNT))

    def test_describe_scene_contains_key_fields(self):
        text = describe_scene(state(bossScene=111111111))
        self.assertIn("bossScene=111111111", text)
        self.assertIn("bossStateAmount=77", text)


if __name__ == "__main__":
    unittest.main()
