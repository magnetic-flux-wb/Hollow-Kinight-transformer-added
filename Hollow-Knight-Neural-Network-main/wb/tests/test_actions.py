"""宏动作解码器的单元测试。

重点验证「时长」和「掩码」这两件容易写错的事：
    - jump 四档按住 A 的帧数是否精确；
    - 蓄力斩是否按住 X 到 charge_frames 才松手；
    - 蓄力期间 move/aim/jump 是否被锁住、dash 是否能取消蓄力；
    - 冲刺冷却时冲刺斩是否退化为普通挥刀。

运行：
    venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

WB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WB / "runtime"))

from hk_rl.actions import (  # noqa: E402
    AIM_DOWN,
    AIM_NONE,
    AIM_UP,
    ATK_CYCLONE,
    ATK_DASH_SLASH,
    ATK_GREAT,
    ATK_NONE,
    ATK_SLASH,
    BTN_ATTACK,
    BTN_CAST,
    BTN_DASH,
    BTN_DOWN,
    BTN_JUMP,
    BTN_LEFT,
    BTN_RIGHT,
    BTN_UP,
    CAST_HOLD,
    CAST_NONE,
    CAST_TAP,
    JUMP_HOLD_FRAMES,
    MOVE_LEFT,
    MOVE_NONE,
    MOVE_RIGHT,
    N_HEADS,
    ActionConfig,
    MacroDecoder,
)


def act(move=MOVE_NONE, aim=AIM_NONE, jump=0, double_jump=0, dash=0, attack=ATK_NONE, cast=CAST_NONE):
    return np.array([move, aim, jump, double_jump, dash, attack, cast], dtype=np.int64)


class JumpDurationTest(unittest.TestCase):
    def test_each_class_holds_exact_frames(self):
        for jump_class in range(1, len(JUMP_HOLD_FRAMES)):
            expected = JUMP_HOLD_FRAMES[jump_class]
            dec = MacroDecoder()
            frames = 0
            # 第一帧发起
            buttons = dec.decode(act(jump=jump_class))
            self.assertIn(BTN_JUMP, buttons)
            frames += 1
            # 之后一直选 none，A 应该继续被按住直到时长用完
            while dec.state.jump_left > 0 and frames < 100:
                buttons = dec.decode(act())
                self.assertIn(BTN_JUMP, buttons)
                frames += 1
            self.assertEqual(frames, expected, f"jump class {jump_class} 应按住 {expected} 帧")

    def test_jump_head_masked_while_holding(self):
        dec = MacroDecoder()
        dec.decode(act(jump=4))
        mask = dec.mask()
        self.assertFalse(mask[2], "按住 A 时 jump 头应被 mask")
        self.assertFalse(mask[3], "按住 A 时 double_jump 头应被 mask")


class ChargeTest(unittest.TestCase):
    def test_great_slash_holds_until_release(self):
        cfg = ActionConfig(charge_frames=30)
        dec = MacroDecoder(cfg)
        buttons = dec.decode(act(attack=ATK_GREAT))
        self.assertIn(BTN_ATTACK, buttons)
        held = 1
        for _ in range(100):
            if dec.state.attack_left == 0:
                break
            buttons = dec.decode(act())
            if BTN_ATTACK in buttons:
                held += 1
        self.assertEqual(held, 30, "应恰好按住 charge_frames 帧")
        # 松手后不应再有 X
        self.assertNotIn(BTN_ATTACK, dec.decode(act()))

    def test_charge_locks_move_aim_jump(self):
        dec = MacroDecoder(ActionConfig(charge_frames=10))
        dec.decode(act(attack=ATK_GREAT))
        mask = dec.mask()
        for index, name in ((0, "move"), (1, "aim"), (2, "jump"), (3, "double_jump"), (5, "attack")):
            self.assertFalse(mask[index], f"蓄力时 {name} 应被锁")
        self.assertTrue(mask[4], "蓄力时 dash 应可选（用于取消）")

    def test_dash_cancels_charge(self):
        dec = MacroDecoder(ActionConfig(charge_frames=30))
        dec.decode(act(attack=ATK_GREAT))
        self.assertGreater(dec.state.attack_left, 0)
        dec.decode(act(dash=1))
        self.assertEqual(dec.state.attack_left, 0, "冲刺应取消蓄力")

    def test_cyclone_holds_direction(self):
        dec = MacroDecoder(ActionConfig(charge_frames=5))
        buttons = dec.decode(act(attack=ATK_CYCLONE))
        self.assertIn(BTN_ATTACK, buttons)
        self.assertIn(BTN_UP, buttons)
        for _ in range(3):
            buttons = dec.decode(act())
            self.assertIn(BTN_UP, buttons, "旋风斩蓄力期间应保持按住方向")


class AttackFormTest(unittest.TestCase):
    def test_slash_is_single_frame_pulse(self):
        dec = MacroDecoder()
        self.assertIn(BTN_ATTACK, dec.decode(act(attack=ATK_SLASH)))
        self.assertNotIn(BTN_ATTACK, dec.decode(act()), "普通挥刀应是单帧脉冲")

    def test_down_slash_presses_down(self):
        dec = MacroDecoder()
        self.assertIn(BTN_DOWN, dec.decode(act(attack=3)))  # ATK_DOWN_SLASH

    def test_dash_slash_when_dash_ready(self):
        dec = MacroDecoder()
        buttons = dec.decode(act(attack=ATK_DASH_SLASH))
        self.assertIn(BTN_DASH, buttons)
        self.assertIn(BTN_ATTACK, buttons)
        self.assertEqual(dec.degraded_dash_slash, 0)

    def test_dash_slash_degrades_when_cooling(self):
        dec = MacroDecoder()
        dec.state.frames_since_dash = 3  # 刚冲刺过，还在冷却
        buttons = dec.decode(act(attack=ATK_DASH_SLASH))
        self.assertNotIn(BTN_DASH, buttons, "冲刺冷却时不应发冲刺")
        self.assertIn(BTN_ATTACK, buttons, "应退化为普通挥刀")
        self.assertEqual(dec.degraded_dash_slash, 1)
        self.assertEqual(dec.last_attack_form, ATK_SLASH)


class CastTest(unittest.TestCase):
    def test_hold_frames(self):
        cfg = ActionConfig(heal_frames=20)
        dec = MacroDecoder(cfg)
        self.assertIn(BTN_CAST, dec.decode(act(cast=CAST_HOLD)))
        frames = 1
        while dec.state.cast_left > 0:
            self.assertIn(BTN_CAST, dec.decode(act()))
            frames += 1
        self.assertEqual(frames, 20)

    def test_tap_is_single_frame(self):
        dec = MacroDecoder()
        self.assertIn(BTN_CAST, dec.decode(act(cast=CAST_TAP)))
        self.assertNotIn(BTN_CAST, dec.decode(act()))

    def test_moving_cancels_heal(self):
        dec = MacroDecoder(ActionConfig(heal_frames=20))
        dec.decode(act(cast=CAST_HOLD))
        dec.decode(act(move=MOVE_RIGHT))
        self.assertEqual(dec.state.cast_left, 0, "移动应打断治疗")


class MoveAimTest(unittest.TestCase):
    def test_directions(self):
        dec = MacroDecoder()
        self.assertIn(BTN_LEFT, dec.decode(act(move=MOVE_LEFT)))
        self.assertIn(BTN_RIGHT, dec.decode(act(move=MOVE_RIGHT)))
        self.assertNotIn(BTN_LEFT, dec.decode(act(move=MOVE_RIGHT)))
        self.assertIn(BTN_UP, dec.decode(act(aim=AIM_UP)))
        self.assertIn(BTN_DOWN, dec.decode(act(aim=AIM_DOWN)))


class ResetTest(unittest.TestCase):
    def test_reset_clears_holds(self):
        dec = MacroDecoder(ActionConfig(charge_frames=30, heal_frames=20))
        dec.decode(act(jump=4, cast=CAST_HOLD, attack=ATK_GREAT))
        dec.reset()
        self.assertEqual(dec.state.jump_left, 0)
        self.assertEqual(dec.state.cast_left, 0)
        self.assertEqual(dec.state.attack_left, 0)
        self.assertTrue(dec.mask().all())

    def test_observation_features_shape(self):
        dec = MacroDecoder()
        dec.decode(act(jump=4))
        feats = dec.observation_features()
        self.assertEqual(feats.shape, (dec.n_observation_features,))
        self.assertGreater(float(feats[0]), 0.0)


class SpecTest(unittest.TestCase):
    def test_action_layout(self):
        dec = MacroDecoder()
        self.assertEqual(N_HEADS, 7)
        with self.assertRaises(ValueError):
            dec.decode(np.zeros(5, dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
