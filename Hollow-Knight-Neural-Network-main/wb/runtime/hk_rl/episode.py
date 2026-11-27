"""战斗会话状态机：把「什么算一局、是胜是负、这局是否有效」集中到一处。

Phase 0 的设计目标：
    - 训练循环、独立评估、报告共用同一套判定，避免 train.py 和 report.py 各写一套；
    - 重载窗口（hp/bossHp 被清零的几帧）不产生新局、不进入 PPO；
    - 有效局先写 pending buffer，确认有效后才并入 rollout；
    - 只用 Python 侧信息即可工作（Track B）；如果 C# 以后加了
      battleId/battleResult 字段，也在这里消费（Track A）。

这个模块不依赖 torch，方便单测。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Iterable

from .scene_guard import is_target_state


# --------------------------------------------------------------------------- 配置/结果
@dataclass
class ValidationConfig:
    """有效局判定参数。默认值对应 Phase 0 方案。"""

    enabled: bool = True
    # 一局至少多少个决策才算有效（20 ms/决策时 200 步 = 4 s 游戏时间）
    min_episode_steps: int = 200
    # 连续多少帧「满血 + 满 Boss 血」才确认新局
    start_confirm_frames: int = 10
    # 上一局结束后至少等多少帧才允许开始下一局
    reload_gap_frames: int = 30
    # 单局上限；超时只记录，不进入 PPO
    max_episode_steps: int = 3000
    # 是否要求 hp == maxHp 且 bossHp == bossMaxHp 才算新局
    require_full_hp: bool = True
    # 场景 / Boss 状态维度
    boss_scene_hash: int = 423158243
    boss_state_amount: int = 77
    # 每个 FixedUpdate 对应的游戏时间（用于换算 time_to_kill）
    fixed_dt: float = 0.02


@dataclass
class EpisodeResult:
    valid: bool
    reason: str | None
    outcome: str  # win / loss / timeout / invalid
    steps: int
    game_time_s: float
    wall_time_s: float
    damage_dealt: float
    damage_taken: float
    heals: int
    start_hp: int
    end_hp: int
    start_boss_hp: int
    end_boss_hp: int
    battle_id: int
    invalid_action_rate: float
    truncated: bool = False


@dataclass
class Observation:
    phase: str
    started: bool = False
    ended: bool = False
    result: EpisodeResult | None = None
    skip_input: bool = False


# --------------------------------------------------------------------------- 工具
def _as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% 置信区间；total=0 时返回 (0, 1)。"""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def classify_legacy_record(record: dict) -> bool:
    """给没有 valid 字段的旧 metrics.jsonl 做回溯分类。

    现有 771 条里应正好把 71 条重载幽灵局标成 False：
        - 胜局但 episode_frames < 200；
        - 胜局但 reward <= 5（重载时 bossHp 从 33 掉到 0 之类的伪伤害）。

    注意：不要把 boss_hp < 0 当成无效条件。真实胜利的最后一击有 overkill，
    boss_hp 也可能是负的（现有 296 个胜局里 289 个如此），它不能区分真假胜局。
    """
    if record.get("valid") is not None:
        return bool(record["valid"])
    if record.get("outcome") == "win":
        if _as_int(record.get("episode_frames"), 0) < 200:
            return False
        if _as_float(record.get("reward"), 0.0) <= 5.0:
            return False
    return True


# --------------------------------------------------------------------------- 状态机
class BattleSession:
    """把连续 state 流切成一局一局，并判定每局是否有效。

    典型用法::

        session = BattleSession(cfg)
        obs = session.observe(state, actions=last_actions)
        if obs.skip_input:
            ...  # 松键、不推理、不统计
        elif obs.started:
            ...  # 重置帧栈/统计
        if obs.ended:
            result = obs.result
    """

    WAIT_SCENE = "WAIT_SCENE"
    WAIT_START = "WAIT_START"
    IN_BATTLE = "IN_BATTLE"
    RELOAD = "RELOAD"

    def __init__(self, config: ValidationConfig | None = None, *, clock=time.monotonic):
        self.cfg = config or ValidationConfig()
        self.clock = clock
        self.phase = self.WAIT_SCENE
        self.frames_since_end = 10**9  # 允许第一次直接开局
        self.last_result_bid: int | None = None
        self.battle_id = 0

        self.steps = 0
        self.damage_dealt = 0.0
        self.damage_taken = 0.0
        self.heals = 0
        self.invalid_action_steps = 0
        self.start_hp = 0
        self.end_hp = 0
        self.start_boss_hp = 0
        self.end_boss_hp = 0
        self._start_wall = 0.0
        self._start_streak = 0
        self._prev_hp: int | None = None
        self._prev_boss_hp: int | None = None
        self._last_state: dict | None = None

    # ------------------------------------------------------------ 查询
    @property
    def in_battle(self) -> bool:
        return self.phase == self.IN_BATTLE

    # ------------------------------------------------------------ 主入口
    def observe(self, state: dict | None, actions: Iterable[int] | None = None) -> Observation:
        if not state:
            self.phase = self.WAIT_SCENE
            return Observation(phase=self.phase, skip_input=True)
        self._last_state = dict(state)

        # 1) 场景
        if not is_target_state(state, self.cfg.boss_scene_hash, self.cfg.boss_state_amount):
            if self.phase == self.IN_BATTLE:
                return self._end(state, invalid="scene_left")
            self.phase = self.WAIT_SCENE
            return Observation(phase=self.phase, skip_input=True)

        # 2) 显式结果事件（Track A；Track B 下 battleResult 不存在，恒为 0）
        result = _as_int(state.get("battleResult"), 0)
        bid = _as_int(state.get("battleId"), 0)
        if result != 0 and bid != self.last_result_bid:
            self.last_result_bid = bid
            if self.phase == self.IN_BATTLE:
                # 结果事件落在死亡/胜利帧上：先把这一帧的伤害/步数记进来
                self._accumulate(state, actions)
                self.steps += 1
                return self._end(state, outcome="win" if result > 0 else "loss")
            # 没在战斗中收到结果：说明漏了开局；不要把它当成新局的结束
            self.phase = self.RELOAD
            self.frames_since_end = 0
            return Observation(phase=self.phase, skip_input=True)

        # 3) 重载窗口：等满血 + 满 Boss 血
        if self.phase == self.RELOAD:
            self.frames_since_end += 1
            if self._fresh_start(state):
                return self._start(state)
            return Observation(phase=self.phase, skip_input=True)

        # 4) 等待开局
        if self.phase in (self.WAIT_SCENE, self.WAIT_START):
            self.frames_since_end += 1
            if self._fresh_start(state):
                return self._start(state)
            self.phase = self.WAIT_START
            return Observation(phase=self.phase, skip_input=True)

        # 5) 战斗中
        self._accumulate(state, actions)
        self.steps += 1
        hp = _as_int(state.get("hp"), 0)
        boss_hp = _as_int(state.get("bossHp"), 0)

        # 先判定真实的胜/负，再处理“两边都归零”的异常状态。
        # 真实胜利的最后一击有 overkill，bossHp 可能是负数；不能把负 bossHp 当无效。
        if boss_hp <= 0 and hp > 0:
            return self._end(state, outcome="win")
        if hp <= 0 and boss_hp > 0:
            return self._end(state, outcome="loss")
        if hp <= 0 and boss_hp <= 0:
            return self._end(state, invalid="both_dead")
        if hp < 0 or boss_hp < 0:
            return self._end(state, invalid="negative_hp")
        if self.steps >= self.cfg.max_episode_steps:
            return self._end(state, outcome="timeout", truncated=True)
        return Observation(phase=self.IN_BATTLE)

    def abort(self, reason: str = "paused") -> None:
        """外部中断（暂停/退出）：丢弃当前局，等待下一次完整开局。"""
        self.phase = self.WAIT_START
        self.frames_since_end = 0
        self._start_streak = 0
        self._prev_hp = None
        self._prev_boss_hp = None
        self.steps = 0

    # ------------------------------------------------------------ 内部
    def _fresh_start(self, state: dict) -> bool:
        cfg = self.cfg
        hp = _as_int(state.get("hp"), 0)
        max_hp = _as_int(state.get("maxHp"), 0)
        boss_hp = _as_int(state.get("bossHp"), 0)
        boss_max = _as_int(state.get("bossMaxHp"), 0)
        boss_state = _as_int(state.get("bossState"), -1)
        amount = _as_int(state.get("bossStateAmount"), -1)

        if not cfg.enabled:
            ok = hp > 0 and boss_hp > 0
        else:
            ok = (
                hp > 0
                and boss_hp > 0
                and max_hp > 0
                and boss_max > 0
                and boss_state >= 0
                and amount == cfg.boss_state_amount
                and self.frames_since_end >= cfg.reload_gap_frames
            )
            if ok and cfg.require_full_hp:
                ok = hp == max_hp and boss_hp == boss_max
        self._start_streak = self._start_streak + 1 if ok else 0
        return self._start_streak >= max(1, cfg.start_confirm_frames)

    def _start(self, state: dict) -> Observation:
        self.phase = self.IN_BATTLE
        self.battle_id += 1
        self.steps = 1
        self.damage_dealt = 0.0
        self.damage_taken = 0.0
        self.heals = 0
        self.invalid_action_steps = 0
        self.start_hp = _as_int(state.get("hp"), 0)
        self.start_boss_hp = _as_int(state.get("bossHp"), 0)
        self.end_hp = self.start_hp
        self.end_boss_hp = self.start_boss_hp
        self._start_wall = self.clock()
        self._prev_hp = self.start_hp
        self._prev_boss_hp = self.start_boss_hp
        self._start_streak = 0
        self.frames_since_end = 0
        return Observation(phase=self.phase, started=True)

    def _accumulate(self, state: dict, actions: Iterable[int] | None) -> None:
        hp = _as_int(state.get("hp"), 0)
        boss_hp = _as_int(state.get("bossHp"), 0)

        # 上一步发出的动作是否包含互斥方向（Idle 位 0 不参与）
        if actions:
            act = set(int(a) for a in actions)
            if (3 in act and 4 in act) or (1 in act and 2 in act):
                self.invalid_action_steps += 1

        if self._prev_hp is not None:
            if hp < self._prev_hp:
                self.damage_taken += self._prev_hp - hp
            elif hp > self._prev_hp:
                self.heals += hp - self._prev_hp
        if self._prev_boss_hp is not None and boss_hp < self._prev_boss_hp:
            self.damage_dealt += self._prev_boss_hp - boss_hp
        self._prev_hp = hp
        self._prev_boss_hp = boss_hp

    def _end(
        self,
        state: dict,
        *,
        outcome: str | None = None,
        invalid: str | None = None,
        truncated: bool = False,
    ) -> Observation:
        steps = max(1, self.steps)
        hp = _as_int(state.get("hp"), 0)
        boss_hp = _as_int(state.get("bossHp"), 0)
        self.end_hp = hp
        self.end_boss_hp = boss_hp

        valid = True
        reason = invalid
        final_outcome = outcome or "invalid"
        if invalid is not None:
            valid = False
            final_outcome = "invalid"
        elif steps < self.cfg.min_episode_steps:
            valid = False
            final_outcome = "invalid"
            reason = "too_short"
        elif outcome == "timeout":
            valid = True
            truncated = True
        else:
            valid = True

        result = EpisodeResult(
            valid=valid,
            reason=reason,
            outcome=final_outcome,
            steps=steps,
            game_time_s=round(steps * float(self.cfg.fixed_dt), 3),
            wall_time_s=round(max(0.0, self.clock() - self._start_wall), 3),
            damage_dealt=round(float(self.damage_dealt), 3),
            damage_taken=round(float(self.damage_taken), 3),
            heals=int(self.heals),
            start_hp=int(self.start_hp),
            end_hp=int(self.end_hp),
            start_boss_hp=int(self.start_boss_hp),
            end_boss_hp=int(self.end_boss_hp),
            battle_id=int(self.battle_id),
            invalid_action_rate=round(self.invalid_action_steps / max(1, steps), 4),
            truncated=bool(truncated),
        )

        self.phase = self.RELOAD
        self.frames_since_end = 0
        self._start_streak = 0
        self._prev_hp = None
        self._prev_boss_hp = None
        self.steps = 0
        return Observation(phase=self.phase, ended=True, result=result, skip_input=True)
