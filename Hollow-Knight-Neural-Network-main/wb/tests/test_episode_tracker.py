"""Phase 0: BattleSession 状态机单元测试。

运行：
    venv\\Scripts\\python.exe -m unittest tests.test_episode_tracker -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

WB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WB / "runtime"))

from hk_rl.episode import (  # noqa: E402
    BattleSession,
    ValidationConfig,
    classify_legacy_record,
    wilson_ci,
)

HASH = 423158243
AMOUNT = 77


def state(**overrides):
    base = {
        "hp": 5,
        "maxHp": 5,
        "bossHp": 800,
        "bossMaxHp": 800,
        "bossState": 1,
        "bossStateAmount": AMOUNT,
        "bossScene": HASH,
        "battleResult": 0,
        "battleId": 0,
    }
    base.update(overrides)
    return base


def config(**overrides):
    values = dict(
        min_episode_steps=2,
        start_confirm_frames=2,
        reload_gap_frames=2,
        max_episode_steps=10,
        require_full_hp=True,
        boss_scene_hash=HASH,
        boss_state_amount=AMOUNT,
    )
    values.update(overrides)
    return ValidationConfig(**values)


def step(session, st, actions=None):
    return session.observe(st, actions=actions)


class BattleSessionTest(unittest.TestCase):
    def test_start_requires_full_hp(self):
        s = BattleSession(config())
        for _ in range(6):
            obs = step(s, state(hp=4, bossHp=700))
            self.assertFalse(obs.started, "不满血不应开局")
        self.assertEqual(s.phase, s.WAIT_START)

    def test_full_hp_starts_after_confirm(self):
        s = BattleSession(config())
        obs1 = step(s, state())
        self.assertFalse(obs1.started)
        obs2 = step(s, state())
        self.assertTrue(obs2.started)
        self.assertEqual(s.phase, s.IN_BATTLE)

    def test_normal_win(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(bossHp=700))
        self.assertFalse(obs.ended)
        obs = step(s, state(bossHp=0))
        self.assertTrue(obs.ended)
        r = obs.result
        self.assertIsNotNone(r)
        self.assertTrue(r.valid)
        self.assertEqual(r.outcome, "win")
        self.assertEqual(r.damage_dealt, 800)
        self.assertEqual(r.damage_taken, 0)

    def test_normal_loss(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(hp=0, bossHp=500))
        self.assertTrue(obs.ended)
        r = obs.result
        self.assertTrue(r.valid)
        self.assertEqual(r.outcome, "loss")
        self.assertEqual(r.damage_taken, 5)
        self.assertEqual(r.damage_dealt, 300)

    def test_both_dead_invalid(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(hp=0, bossHp=0))
        self.assertTrue(obs.ended)
        self.assertFalse(obs.result.valid)
        self.assertEqual(obs.result.outcome, "invalid")
        self.assertEqual(obs.result.reason, "both_dead")

    def test_negative_boss_hp_is_win(self):
        # 真实胜利的 overkill 会让 bossHp 为负，必须算胜
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(bossHp=-50))
        self.assertTrue(obs.ended)
        self.assertTrue(obs.result.valid)
        self.assertEqual(obs.result.outcome, "win")
        self.assertEqual(obs.result.damage_dealt, 850)

    def test_negative_player_hp_is_loss(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(hp=-1, bossHp=500))
        self.assertTrue(obs.ended)
        self.assertTrue(obs.result.valid)
        self.assertEqual(obs.result.outcome, "loss")

    def test_both_negative_invalid(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(hp=-1, bossHp=-50))
        self.assertTrue(obs.ended)
        self.assertFalse(obs.result.valid)
        self.assertEqual(obs.result.outcome, "invalid")

    def test_too_short_invalid(self):
        s = BattleSession(config(min_episode_steps=10))
        step(s, state())
        step(s, state())
        obs = step(s, state(bossHp=0))
        self.assertTrue(obs.ended)
        self.assertFalse(obs.result.valid)
        self.assertEqual(obs.result.reason, "too_short")

    def test_reload_ghost_does_not_start(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        win = step(s, state(bossHp=0))
        self.assertTrue(win.result.valid)
        # 重载窗口：血量被清零/负值，不应产生新局
        for _ in range(4):
            obs = step(s, state(hp=0, bossHp=-50))
            self.assertFalse(obs.started)
            self.assertFalse(obs.ended)
            self.assertTrue(obs.skip_input)
        # 再等满血 + 满 Boss 血，才允许新局
        self.assertFalse(step(s, state()).started)
        obs = step(s, state())
        self.assertTrue(obs.started)

    def test_scene_left_invalid(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(bossScene=111111111))
        self.assertTrue(obs.ended)
        self.assertFalse(obs.result.valid)
        self.assertEqual(obs.result.reason, "scene_left")

    def test_timeout_truncated(self):
        s = BattleSession(config(max_episode_steps=3))
        step(s, state())
        step(s, state())
        step(s, state(bossHp=790))  # steps=2
        obs = step(s, state(bossHp=780))  # steps=3 -> timeout
        self.assertTrue(obs.ended)
        self.assertTrue(obs.result.valid)
        self.assertEqual(obs.result.outcome, "timeout")
        self.assertTrue(obs.result.truncated)

    def test_explicit_result_consumed_once(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        obs = step(s, state(bossHp=0, battleResult=1, battleId=1))
        self.assertTrue(obs.ended)
        self.assertTrue(obs.result.valid)
        self.assertEqual(obs.result.outcome, "win")
        # 同一个结果事件重复出现，不应再次结束
        for _ in range(3):
            obs = step(s, state(battleResult=1, battleId=1))
            self.assertFalse(obs.ended)

    def test_invalid_action_rate(self):
        s = BattleSession(config(min_episode_steps=3))
        step(s, state())
        step(s, state())
        step(s, state(bossHp=790), actions=[3, 4, 7])  # 左右同按
        step(s, state(bossHp=780), actions=[7])
        obs = step(s, state(hp=0, bossHp=700), actions=[1, 2, 7])  # 上下同按 + 死亡
        self.assertTrue(obs.ended)
        self.assertGreater(obs.result.invalid_action_rate, 0.0)

    def test_abort(self):
        s = BattleSession(config())
        step(s, state())
        step(s, state())
        self.assertTrue(s.in_battle)
        s.abort("paused")
        self.assertFalse(s.in_battle)
        # 需要重新满足 reload_gap(2) + confirm(2)：前两帧只是等 gap，第三帧才 start
        self.assertFalse(step(s, state()).started)
        self.assertFalse(step(s, state()).started)
        obs = step(s, state())
        self.assertTrue(obs.started)


class LegacyClassifierTest(unittest.TestCase):
    def test_fake_records(self):
        self.assertFalse(classify_legacy_record({"outcome": "win", "episode_frames": 13, "reward": 1.0, "boss_hp": -37}))
        self.assertFalse(classify_legacy_record({"outcome": "win", "episode_frames": 500, "reward": 0.99, "boss_hp": 0}))
        # 真实胜利也会 overkill（boss_hp 为负），不能据此判无效
        self.assertTrue(classify_legacy_record({"outcome": "win", "episode_frames": 1500, "reward": 300, "boss_hp": -5}))
        self.assertTrue(classify_legacy_record({"outcome": "win", "episode_frames": 1500, "reward": 600, "boss_hp": 0}))
        self.assertTrue(classify_legacy_record({"outcome": "win", "episode_frames": 1500, "reward": 600, "boss_hp": 0, "valid": True}))
        self.assertFalse(classify_legacy_record({"outcome": "loss", "episode_frames": 1500, "reward": 300, "boss_hp": 500, "valid": False}))


class WilsonTest(unittest.TestCase):
    def test_interval(self):
        lo, hi = wilson_ci(0, 0)
        self.assertEqual((lo, hi), (0.0, 1.0))
        lo, hi = wilson_ci(12, 20)
        self.assertLess(lo, 0.6)
        self.assertGreater(hi, 0.6)
        lo, hi = wilson_ci(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.2)


if __name__ == "__main__":
    unittest.main()
