"""观测构建（features / obs）的单元测试。

重点验证两件事：

1. **重构无副作用**：新的 ``FeatureBuilder`` 与改动前的 ``DataHandler.treat_data``
   逐位一致。这里把改动前的算法原样抄了一份作为基准，任何字段顺序/归一化写错
   都会立刻暴露。
2. **窗口等价**：``WindowBuilder`` 产出的 ``flat`` 与上游「先用首帧填满、之后追加
   并截断」的帧栈完全一致，保证 P1 不改变 MLP 的输入。

运行：
    venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

WB = Path(__file__).resolve().parents[1]
PROJECT = WB.parent
sys.path.insert(0, str(WB / "runtime"))
sys.path.insert(0, str(PROJECT))

from Python.Src.Data.DataHandler import (  # noqa: E402
    MAX_BOSS_VELOCITY_X,
    MAX_BOSS_VELOCITY_Y,
    MAX_PLAYER_VELOCITY_X,
    MAX_PLAYER_VELOCITY_Y,
    MAX_POSITION_X,
    MAX_POSITION_Y,
    MIN_POSITION_X,
    MIN_POSITION_Y,
    DataHandler,
)
from hk_rl.features import (  # noqa: E402
    BASE_DIM,
    COOLDOWN_DIM,
    DERIVED_DIM,
    FeatureBuilder,
    ObsSpec,
    one_hot,
)
from hk_rl.obs import WindowBuilder, actions_to_vector  # noqa: E402

AMOUNT = 77


# --------------------------------------------------------------------------- 基准实现
def legacy_treat_data(data: dict) -> np.ndarray:
    """改动前的 DataHandler.treat_data 原样拷贝，仅作回归基准。"""
    if not data:
        return np.array([], dtype=float)

    result = []

    pos_player = np.array([data.get('px', 0.0), data.get('py', 0.0)])
    pos_boss = np.array([data.get('bx', 0.0), data.get('by', 0.0)])
    pos_delta = pos_boss - pos_player

    range_x = MAX_POSITION_X - MIN_POSITION_X
    range_y = MAX_POSITION_Y - MIN_POSITION_Y

    pos_delta_norm = pos_delta / np.array([range_x, range_y])
    pos_delta_norm = np.clip(pos_delta_norm, -1, 1)

    result.append(float(pos_delta_norm[0]))
    result.append(float(pos_delta_norm[1]))

    velocity_player = np.array([data.get('pvx', 0.0), data.get('pvy', 0.0)])
    velocity_boss = np.array([data.get('bvx', 0.0), data.get('bvy', 0.0)])
    velocity_delta = velocity_boss - velocity_player

    result.append(float(velocity_delta[0]) / (MAX_BOSS_VELOCITY_X + MAX_PLAYER_VELOCITY_X))
    result.append(float(velocity_delta[1]) / (MAX_BOSS_VELOCITY_Y + MAX_PLAYER_VELOCITY_Y))

    for key, value in data.items():
        if isinstance(value, bool):
            result.append(1.0 if value else 0.0)
            continue

        elif key == 'bossState':
            one_hot_vec = [0.0] * data['bossStateAmount']
            if value is not None and 0 <= int(value) < data['bossStateAmount']:
                one_hot_vec[int(value)] = 1.0
            result.extend(one_hot_vec)
            continue

        else:
            if value is None:
                result.append(-1.0)
                continue
            else:
                skip = [
                    'maxHp', 'maxSoul', 'bossMaxHp', 'bossStateAmount',
                    'px', 'py', 'bx', 'by', 'bossScene',
                    'bvx', 'bvy', 'bossState',
                ]
                if key in skip:
                    continue

                match key:
                    case 'pvx':
                        result.append(float(value / MAX_PLAYER_VELOCITY_X))
                        continue
                    case 'pvy':
                        result.append(float(value / MAX_PLAYER_VELOCITY_Y))
                        continue
                    case 'hp':
                        max_hp = data.get('maxHp', 1)
                        result.append(float(value / max_hp) if max_hp > 0 else 0.0)
                        continue
                    case 'soul':
                        max_soul = data.get('maxSoul', 1)
                        result.append(float(value / max_soul) if max_soul > 0 else 0.0)
                        continue
                    case 'bossHp':
                        max_boss_hp = data.get('bossMaxHp', 1)
                        result.append(float(value / max_boss_hp) if max_boss_hp > 0 else 0.0)
                        continue

                result.append(float(value))

    return np.array(result, dtype=float)


# --------------------------------------------------------------------------- 测试数据
def make_state(**overrides) -> dict:
    """按 ClientPipe 的真实键顺序构造一帧 state（legacy 基准依赖插入顺序）。"""
    state = {
        "px": 20.0, "py": 30.0, "pvx": 3.0, "pvy": -1.5,
        "hp": 5, "maxHp": 9, "soul": 33, "maxSoul": 99,
        "facingRight": True, "onGround": True,
        "jumping": False, "dashing": False, "invulnerable": False, "isAttacking": False,
        "bx": 24.5, "by": 31.0, "bvx": -7.0, "bvy": 0.5,
        "bossHp": 640, "bossMaxHp": 800, "bossState": 12,
        "bossStateAmount": AMOUNT, "bossScene": 423158243,
    }
    state.update(overrides)
    return state


STATES = [
    make_state(),
    make_state(px=16.2, py=28.9, pvx=0.0, pvy=0.0, bossState=0, hp=9, soul=0),
    make_state(bx=20.0, by=30.0, bvx=0.0, bvy=0.0, bossHp=0, isAttacking=True, jumping=True),
    make_state(bossState=None),
    make_state(bossState=999),
    make_state(px=37.7, py=40.0, bx=15.3, by=28.4),
]


class FeatureRegressionTest(unittest.TestCase):
    """新特征构造必须与改动前的上游实现逐位一致。"""

    def test_datahandler_matches_legacy_bitwise(self):
        for index, state in enumerate(STATES):
            new = DataHandler.treat_data(state)
            old = legacy_treat_data(state)
            self.assertEqual(new.shape, old.shape, f"state[{index}] 维度不一致")
            np.testing.assert_array_equal(
                new.astype(np.float32), old.astype(np.float32), err_msg=f"state[{index}] 数值不一致"
            )

    def test_feature_builder_matches_legacy_bitwise(self):
        spec = ObsSpec(n_boss_states=AMOUNT, window=4)
        builder = FeatureBuilder(spec)
        for index, state in enumerate(STATES):
            builder.reset()
            frame = builder(state)
            flat = np.concatenate([frame.cont, one_hot(frame.boss_id, spec.n_boss_states)])
            expected = legacy_treat_data(state).astype(np.float32)
            self.assertEqual(flat.shape, expected.shape, f"state[{index}] 维度不一致")
            np.testing.assert_array_equal(flat, expected, err_msg=f"state[{index}] 数值不一致")

    def test_frame_dim_is_92(self):
        spec = ObsSpec(n_boss_states=AMOUNT, window=4)
        self.assertEqual(spec.cont_dim, BASE_DIM)
        self.assertEqual(spec.frame_dim, 92)
        self.assertEqual(spec.flat_dim, 368)


class WindowBuilderTest(unittest.TestCase):
    def setUp(self):
        self.spec = ObsSpec(n_boss_states=AMOUNT, window=4)
        self.builder = WindowBuilder(self.spec)

    def test_first_push_pads_with_first_frame(self):
        win = self.builder.push(STATES[0])
        expected = np.concatenate([legacy_treat_data(STATES[0]).astype(np.float32)] * 4)
        np.testing.assert_array_equal(win.flat, expected)
        np.testing.assert_array_equal(win.mask, np.array([False, False, False, True]))

    def test_window_slides_and_matches_legacy_stack(self):
        legacy: list[np.ndarray] = []
        for seen, state in enumerate(STATES, start=1):
            win = self.builder.push(state)
            data = legacy_treat_data(state).astype(np.float32)
            if not legacy:
                legacy = [data] * self.spec.window
            else:
                legacy.append(data)
                if len(legacy) > self.spec.window:
                    legacy = legacy[-self.spec.window:]
            np.testing.assert_array_equal(win.flat, np.concatenate(legacy))
            self.assertTrue(bool(win.mask[-1]))
            # 前 3 次 push 时窗口里还留着开局的填充帧
            self.assertEqual(int(win.mask.sum()), min(seen, self.spec.window))

    def test_reset_restores_padding(self):
        for state in STATES:
            self.builder.push(state)
        self.builder.reset()
        win = self.builder.push(STATES[0])
        np.testing.assert_array_equal(win.mask, np.array([False, False, False, True]))

    def test_prev_action_alignment(self):
        self.builder.push(STATES[0])
        win = self.builder.push(STATES[1], prev_action=actions_to_vector([2, 5], 9))
        np.testing.assert_array_equal(win.prev_act[-1], actions_to_vector([2, 5], 9))
        self.assertEqual(float(win.prev_act[-1].sum()), 2.0)

    def test_prev_action_accepts_torch_tensor(self):
        import torch

        win = self.builder.push(STATES[0], prev_action=torch.ones(9))
        np.testing.assert_array_equal(win.prev_act[-1], np.ones(9, dtype=np.float32))

    def test_prev_action_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            self.builder.push(STATES[0], prev_action=np.zeros(3))


class SpecFlagsTest(unittest.TestCase):
    def test_cooldowns_add_nine_dims(self):
        spec = ObsSpec(n_boss_states=AMOUNT, window=4, use_cooldowns=True)
        self.assertEqual(spec.cont_dim, BASE_DIM + COOLDOWN_DIM)
        self.assertEqual(spec.frame_dim, BASE_DIM + COOLDOWN_DIM + AMOUNT)
        builder = FeatureBuilder(spec)
        frame = builder(make_state(dashCooldown=0.3, attackCooldownTime=0.6, canCast=True))
        self.assertEqual(frame.cont.shape, (spec.cont_dim,))
        extras = frame.cont[BASE_DIM:]
        self.assertAlmostEqual(float(extras[0]), 0.5, places=5)
        self.assertAlmostEqual(float(extras[3]), 1.0, places=5)
        self.assertAlmostEqual(float(extras[4]), 1.0, places=5)

    def test_derived_timers_add_four_dims(self):
        spec = ObsSpec(n_boss_states=AMOUNT, window=4, derived_timers=True)
        self.assertEqual(spec.cont_dim, BASE_DIM + DERIVED_DIM)
        builder = FeatureBuilder(spec)
        builder(make_state(bossState=3, hp=5))
        frame = builder(make_state(bossState=3, hp=4))
        derived = frame.cont[BASE_DIM:]
        self.assertEqual(derived.shape, (DERIVED_DIM,))
        self.assertGreater(float(derived[0]), 0.0)   # bossState 年龄在增长
        self.assertAlmostEqual(float(derived[1]), 0.0, places=5)  # 本帧刚受伤
        self.assertAlmostEqual(float(derived[3]), 1.0, places=5)  # just_hurt

    def test_build_obs_spec_defaults_match_upstream(self):
        from hk_rl.obs import build_obs_spec

        spec = build_obs_spec({"env": {"num_frames": 4, "boss_state_amount": AMOUNT}})
        self.assertEqual(spec.window, 4)
        self.assertEqual(spec.flat_dim, 368)
        self.assertFalse(spec.use_cooldowns)
        self.assertFalse(spec.derived_timers)

    def test_build_obs_spec_window_override(self):
        from hk_rl.obs import build_obs_spec

        spec = build_obs_spec(
            {"env": {"num_frames": 4, "boss_state_amount": AMOUNT}, "model": {"window": 32}}
        )
        self.assertEqual(spec.window, 32)
        self.assertEqual(spec.flat_dim, 92 * 32)


if __name__ == "__main__":
    unittest.main()
