"""单帧观测 → 特征向量（train / eval / check 共用）。

设计要点
--------
1. 基线直接复用上游 ``DataHandler.treat_data`` 的 92 维输出::

       [4 维相对位置/速度][2 维玩家速度][3 维资源][6 维布尔][77 维 bossState one-hot]

   在 ``use_cooldowns=False``、``derived_timers=False`` 时，本项目输出与上游逐位
   一致，因此 P1 重构不会改变任何既有行为（旧 checkpoint 仍可直接加载）。

2. 可选接入 ``ClientPipe`` 已经解出、但上游 ``DataHandler`` 丢弃的冷却/计时器字段
   （``use_cooldowns``），以及派生时序量（``derived_timers``）。

3. 字段顺序显式写死，不依赖 dict 的插入顺序。上游 ``treat_data`` 遍历
   ``data.items()``，管道一旦增减字段，特征向量就会静默错位——这里不会再发生。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- 维度
#: DataHandler.treat_data 的连续部分（不含 bossState one-hot）
BASE_DIM = 15
#: 冷却/计时器块：dashCooldown / shadowDashCD / attackRecovery / attackCooldown / 5 个布尔
COOLDOWN_DIM = 9
#: 派生时序量：bossStateAge / 距上次受伤 / 距上次出刀 / 本帧受伤
DERIVED_DIM = 4

# --------------------------------------------------------------------------- 归一化
# 冷却/后摇的量级来自游戏内实测（约 0.4–0.6 s）。换 BOSS 或换游戏版本后需要复核，
# 因为固定归一化常数只影响特征尺度，不影响正确性。
MAX_DASH_COOLDOWN = 0.6
MAX_SHADOW_DASH_COOLDOWN = 0.6
MAX_ATTACK_RECOVERY = 0.6
MAX_ATTACK_COOLDOWN = 0.6

#: bossState 年龄的饱和刻度（帧）：age=32 时该特征约 0.5
STATE_AGE_SCALE = 32.0
#: 「距上次事件」类特征的归一刻度（帧）
EVENT_AGE_SCALE = 32.0


@dataclass(frozen=True)
class ObsSpec:
    """一份观测规格：train / eval / check / checkpoint 都用它描述输入形状。"""

    n_boss_states: int = 77
    window: int = 4
    n_actions: int = 9
    use_cooldowns: bool = False
    derived_timers: bool = False

    @property
    def cont_dim(self) -> int:
        return (
            BASE_DIM
            + (COOLDOWN_DIM if self.use_cooldowns else 0)
            + (DERIVED_DIM if self.derived_timers else 0)
        )

    @property
    def frame_dim(self) -> int:
        return self.cont_dim + self.n_boss_states

    @property
    def flat_dim(self) -> int:
        return self.frame_dim * self.window

    def describe(self) -> str:
        extras = []
        if self.use_cooldowns:
            extras.append("cooldowns")
        if self.derived_timers:
            extras.append("derived")
        return (
            f"window={self.window} cont={self.cont_dim} boss_states={self.n_boss_states} "
            f"frame={self.frame_dim} flat={self.flat_dim} extras={','.join(extras) or 'none'}"
        )

    def as_dict(self) -> dict:
        return {
            "n_boss_states": self.n_boss_states,
            "window": self.window,
            "n_actions": self.n_actions,
            "use_cooldowns": self.use_cooldowns,
            "derived_timers": self.derived_timers,
            "cont_dim": self.cont_dim,
            "frame_dim": self.frame_dim,
            "flat_dim": self.flat_dim,
        }


@dataclass(frozen=True)
class Frame:
    """一帧：连续特征 + bossState 索引（-1 表示无/越界）。"""

    cont: np.ndarray  # (cont_dim,) float32
    boss_id: int


def one_hot(boss_id: int, n: int) -> np.ndarray:
    vec = np.zeros(int(n), dtype=np.float32)
    if 0 <= int(boss_id) < int(n):
        vec[int(boss_id)] = 1.0
    return vec


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class FeatureBuilder:
    """有状态的单帧特征构造器（只为 ``derived_timers`` 保留跨帧计数）。

    每局开始时调用 ``reset()``；``__call__`` 返回一帧 ``Frame``。
    """

    def __init__(self, spec: ObsSpec):
        self.spec = spec
        self.reset()

    # ------------------------------------------------------------------ 生命周期
    def reset(self) -> None:
        self._prev_boss_id: int | None = None
        self._prev_hp = None
        self._boss_state_age = 0
        self._frames_since_hurt = 0
        self._frames_since_attack = 0

    # ------------------------------------------------------------------ 主入口
    def __call__(self, state: dict) -> Frame:
        # 延迟导入：DataHandler 依赖项目根目录在 sys.path 上（config.ensure_project 负责）
        from Python.Src.Data.DataHandler import DataHandler

        base = DataHandler.treat_data(state)
        if base.size < BASE_DIM + self.spec.n_boss_states:
            # 空/残缺状态：返回固定维度的零帧，避免下游 shape 抖动
            return Frame(cont=np.zeros(self.spec.cont_dim, dtype=np.float32), boss_id=-1)

        cont = base[:BASE_DIM].astype(np.float32, copy=True)

        boss_raw = state.get("bossState")
        boss_id = int(boss_raw) if boss_raw is not None else -1
        if not 0 <= boss_id < self.spec.n_boss_states:
            boss_id = -1

        if self.spec.use_cooldowns:
            cont = np.concatenate([cont, self._cooldowns(state)]).astype(np.float32, copy=False)

        if self.spec.derived_timers:
            cont = np.concatenate([cont, self._derived(state, boss_id)]).astype(np.float32, copy=False)

        return Frame(cont=cont, boss_id=boss_id)

    # ------------------------------------------------------------------ 特征块
    @staticmethod
    def _ratio(value, scale: float) -> float:
        v = _float_or_none(value)
        if v is None or not scale:
            return 0.0
        return float(np.clip(v / scale, 0.0, 1.0))

    def _cooldowns(self, state: dict) -> np.ndarray:
        """9 维：4 个计时器（归一化到 [0,1]）+ 5 个行为布尔。"""
        return np.array(
            [
                self._ratio(state.get("dashCooldown"), MAX_DASH_COOLDOWN),
                self._ratio(state.get("shadowDashCoolDown"), MAX_SHADOW_DASH_COOLDOWN),
                self._ratio(state.get("attackRecoveryTime"), MAX_ATTACK_RECOVERY),
                self._ratio(state.get("attackCooldownTime"), MAX_ATTACK_COOLDOWN),
                1.0 if state.get("canCast") else 0.0,
                1.0 if state.get("focusing") else 0.0,
                1.0 if state.get("casting") else 0.0,
                1.0 if state.get("falling") else 0.0,
                1.0 if state.get("doubleJumping") else 0.0,
            ],
            dtype=np.float32,
        )

    def _derived(self, state: dict, boss_id: int) -> np.ndarray:
        """4 维派生时序量；会更新内部计数（因此必须在 reset 之后按帧调用）。

        这些量本来也能由 Transformer 从窗口里数出来，但显式给出可以让网络把容量
        用在更高阶的模式上，收敛更快。
        """
        if boss_id != self._prev_boss_id:
            self._boss_state_age = 0
        else:
            self._boss_state_age += 1

        hp = _float_or_none(state.get("hp"))
        hurt = self._prev_hp is not None and hp is not None and hp < self._prev_hp
        self._frames_since_hurt = 0 if hurt else self._frames_since_hurt + 1

        attacking = bool(state.get("isAttacking"))
        self._frames_since_attack = 0 if attacking else self._frames_since_attack + 1

        self._prev_boss_id = boss_id
        if hp is not None:
            self._prev_hp = hp

        state_age = 1.0 - 1.0 / (1.0 + self._boss_state_age / STATE_AGE_SCALE)
        return np.array(
            [
                state_age,
                min(self._frames_since_hurt, 9999) / EVENT_AGE_SCALE,
                min(self._frames_since_attack, 9999) / EVENT_AGE_SCALE,
                1.0 if hurt else 0.0,
            ],
            dtype=np.float32,
        )
