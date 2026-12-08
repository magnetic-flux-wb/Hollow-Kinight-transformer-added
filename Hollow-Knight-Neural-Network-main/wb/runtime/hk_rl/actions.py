"""宏动作空间：把「选招式」翻译成逐帧按键时序。

策略每帧输出 7 组分类（而不是 9 个独立伯努利位）：

    move(3)  aim(3)  jump(5)  double_jump(2)  dash(2)  attack(7)  cast(3)

解码器负责把它们翻译成 ``VirtualGamePad`` 的按键索引，并维护「按住」状态：

    jump 四档        -> 按住 A 分别是 2 / 8 / 14 / 24 帧（标定值见 jump_calibration）
    cast 长按        -> 按住 B 共 heal_frames 帧（治疗需要持续按住）
    attack 蓄力/旋风 -> 按住 X 共 charge_frames 帧后松开
    其余             -> 单帧脉冲（按下即松开）

按住期间，对应的分类头会被 mask 掉，避免策略对「自己无法选择」的动作负责。

为什么要这样做：原先每帧独立采样的 9 个伯努利位，其「连续按住 k 帧」的概率是 p^k。
p(跳)=0.19 时平均只能按住 1.2 帧，因此永远跳不到满高度；p(施法)=0.35 时连续按住
45 帧的概率约 1e-20，因此永远治不了疗。时长必须变成**显式的决策**，而不是采样噪声。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- 按键索引
# 与 Python/Src/Utils/VirtualGamePad.py 的 commands 一致
BTN_IDLE = 0
BTN_UP = 1
BTN_DOWN = 2
BTN_LEFT = 3
BTN_RIGHT = 4
BTN_JUMP = 5
BTN_DASH = 6
BTN_ATTACK = 7
BTN_CAST = 8

# --------------------------------------------------------------------------- 动作头
HEAD_NAMES = ("move", "aim", "jump", "double_jump", "dash", "attack", "cast")
HEAD_SIZES = (3, 3, 5, 2, 2, 7, 3)
N_HEADS = len(HEAD_NAMES)

MOVE_NONE, MOVE_LEFT, MOVE_RIGHT = 0, 1, 2
AIM_NONE, AIM_UP, AIM_DOWN = 0, 1, 2

#: jump 档位 -> 按住 A 的帧数（0 表示不跳）。数值来自 jump_calibration 的实测曲线。
JUMP_HOLD_FRAMES = (0, 2, 8, 14, 24)

#: attack 形态
ATK_NONE, ATK_SLASH, ATK_UP_SLASH, ATK_DOWN_SLASH, ATK_DASH_SLASH, ATK_GREAT, ATK_CYCLONE = range(7)
ATTACK_NAMES = ("none", "slash", "up_slash", "down_slash", "dash_slash", "great_slash", "cyclone")

CAST_NONE, CAST_TAP, CAST_HOLD = 0, 1, 2


@dataclass(frozen=True)
class ActionConfig:
    """时长参数。默认值按实测/公开资料定，写进 config.toml 后可以随时改。"""

    #: 蓄力斩/旋风斩：从按下到松手的总帧数。初斩约 14 帧 + 无护符蓄力约 68 帧 = 82，
    #: 取 100 作为保守值，保证带/不带「骨钉大师的荣耀」都能蓄满。
    charge_frames: int = 100
    #: 治疗（长按 B）需要的帧数；约 45 帧 ≈ 0.9 s。
    heal_frames: int = 45
    #: 单帧脉冲长度（攻击/冲刺/二段跳）
    pulse_frames: int = 1
    #: 冲刺斩要求冲刺可用；不可用时退化为普通挥刀。
    dash_slash_fallback_to_slash: bool = True
    #: 冲刺冷却帧数（0.6 s @ 50 Hz）。由解码器自己数，不依赖 mod 的静态常量。
    dash_cooldown_frames: int = 30


@dataclass
class DecoderState:
    """跨帧的按住状态。每局开始 reset()。"""

    jump_left: int = 0
    attack_left: int = 0          # >0 表示正在蓄力（按住 X）
    attack_release_modifier: int = AIM_NONE   # 蓄满松手时要不要按 上/下
    cast_left: int = 0
    pulse_left: dict[int, int] = field(default_factory=dict)  # 按钮 -> 剩余脉冲帧
    # 距上次冲刺的帧数；初值很大表示「可用」
    frames_since_dash: int = 1_000_000


class MacroDecoder:
    """把 7 组分类翻译成每帧按键，并维护按住状态。"""

    def __init__(self, cfg: ActionConfig | None = None):
        self.cfg = cfg or ActionConfig()
        self.state = DecoderState()
        self.last_attack_form: int = ATK_NONE
        self.degraded_dash_slash = 0  # 冲刺冷却导致冲刺斩退化的次数

    # ------------------------------------------------------------------ 生命周期
    def reset(self) -> None:
        self.state = DecoderState()
        self.last_attack_form = ATK_NONE

    # ------------------------------------------------------------------ 掩码
    def mask(self) -> np.ndarray:
        """返回 (7,) 的可用性掩码；False 表示该头本帧不可选。

        - jump 正在按住 A   -> 不能再选跳跃（需要先松开）
        - attack 正在蓄力   -> 不能重选攻击形态
        - cast 正在长按     -> 不能再选施法
        """
        mask = np.ones(N_HEADS, dtype=bool)
        if self.state.jump_left > 0:
            mask[2] = False  # jump：A 还按着，需要先松开
            mask[3] = False  # double_jump：同上，产生不了新的按下边沿
        if self.state.attack_left > 0:
            # 蓄力时角色被定住：锁住移动/瞄准/跳跃，避免瞄准头污染释放修饰键。
            # 只保留 dash —— 冲刺会取消蓄力（游戏机制）。
            mask[0] = False  # move
            mask[1] = False  # aim
            mask[2] = False  # jump
            mask[3] = False  # double_jump
            mask[5] = False  # attack
        if self.state.cast_left > 0:
            mask[6] = False  # cast
        return mask

    # ------------------------------------------------------------------ 主入口
    def decode(self, action: np.ndarray) -> list[int]:
        """把本帧动作翻译成要按下的按钮索引列表；内部会推进一帧计时。"""
        action = np.asarray(action, dtype=np.int64).reshape(-1)
        if action.size != N_HEADS:
            raise ValueError(f"动作应有 {N_HEADS} 个分量，实际 {action.size}")

        st = self.state
        st.frames_since_dash += 1
        buttons: set[int] = set()
        move, aim, jump, double_jump, dash, attack, cast = (int(x) for x in action)

        # ---- 中断类 --------------------------------------------------------
        # 冲刺会取消蓄力（游戏机制）
        if st.attack_left > 0 and dash:
            st.attack_left = 0
            st.attack_release_modifier = AIM_NONE
        # 治疗需要站立不动：移动或起跳会打断
        if st.cast_left > 0 and (move != MOVE_NONE or jump > 0):
            st.cast_left = 0

        # ---- 已激活的按住（本帧优先）--------------------------------------
        was_charging = st.attack_left > 0
        if st.jump_left > 0:
            buttons.add(BTN_JUMP)
            st.jump_left -= 1
        if st.cast_left > 0:
            buttons.add(BTN_CAST)
            st.cast_left -= 1
        if st.attack_left > 0:
            buttons.add(BTN_ATTACK)
            if st.attack_release_modifier == AIM_UP:
                buttons.add(BTN_UP)
            elif st.attack_release_modifier == AIM_DOWN:
                buttons.add(BTN_DOWN)
            st.attack_left -= 1

        # ---- 本帧新选择 ----------------------------------------------------
        # 蓄力期间角色被定住：移动与瞄准都不生效（同时也避免污染释放修饰键）
        # 招式自带方向时以招式为准，避免 up/down 同时按下（会把 valid_action 拉低）
        form_direction = None
        if attack in (ATK_UP_SLASH, ATK_CYCLONE):
            form_direction = BTN_UP
        elif attack == ATK_DOWN_SLASH:
            form_direction = BTN_DOWN

        if not was_charging:
            if move == MOVE_LEFT:
                buttons.add(BTN_LEFT)
            elif move == MOVE_RIGHT:
                buttons.add(BTN_RIGHT)
            if form_direction is not None:
                buttons.add(form_direction)
            elif aim == AIM_UP:
                buttons.add(BTN_UP)
            elif aim == AIM_DOWN:
                buttons.add(BTN_DOWN)

        if jump > 0 and st.jump_left == 0:
            st.jump_left = max(0, JUMP_HOLD_FRAMES[jump] - 1)
            buttons.add(BTN_JUMP)
        if double_jump and st.jump_left == 0:
            # 二段跳 = 空中再按一次 A（是否真的能跳由游戏判定）
            buttons.add(BTN_JUMP)

        if dash:
            self._pulse(BTN_DASH, buttons)
            st.frames_since_dash = 0

        if attack != ATK_NONE and not was_charging and st.attack_left == 0:
            self.last_attack_form = attack
            if attack in (ATK_GREAT, ATK_CYCLONE):
                st.attack_left = max(0, self.cfg.charge_frames - 1)
                st.attack_release_modifier = AIM_UP if attack == ATK_CYCLONE else AIM_NONE
                buttons.add(BTN_ATTACK)
                if attack == ATK_CYCLONE:
                    buttons.add(BTN_UP)
            elif attack == ATK_DASH_SLASH:
                if self.dash_ready:
                    self._pulse(BTN_DASH, buttons)
                    self._pulse(BTN_ATTACK, buttons)
                    st.frames_since_dash = 0
                elif self.cfg.dash_slash_fallback_to_slash:
                    self.degraded_dash_slash += 1
                    self.last_attack_form = ATK_SLASH
                    self._pulse(BTN_ATTACK, buttons)
            else:
                if attack == ATK_UP_SLASH:
                    buttons.add(BTN_UP)
                elif attack == ATK_DOWN_SLASH:
                    buttons.add(BTN_DOWN)
                self._pulse(BTN_ATTACK, buttons)

        if cast == CAST_TAP:
            self._pulse(BTN_CAST, buttons)
        elif cast == CAST_HOLD and st.cast_left == 0:
            st.cast_left = max(0, self.cfg.heal_frames - 1)
            buttons.add(BTN_CAST)

        self._advance_pulses(buttons)
        return sorted(buttons)

    # ------------------------------------------------------------------ 状态查询
    @property
    def dash_ready(self) -> bool:
        """冲刺是否可用。

        mod 的 `dashCooldown` 是静态常量（恒 0.6），不能用它判断剩余冷却；
        这里用「距上次冲刺的帧数」自己数。
        """
        return self.state.frames_since_dash >= self.cfg.dash_cooldown_frames

    # ------------------------------------------------------------------ 内部
    def _pulse(self, button: int, buttons: set[int]) -> None:
        buttons.add(button)
        self.state.pulse_left[button] = max(self.state.pulse_left.get(button, 0), self.cfg.pulse_frames)

    def _advance_pulses(self, buttons: set[int]) -> None:
        """脉冲按钮在 pulse_frames 帧内保持按下；超时后从状态里移除。"""
        for button in list(self.state.pulse_left):
            if button in buttons:
                continue
            self.state.pulse_left[button] -= 1
            if self.state.pulse_left[button] <= 0:
                del self.state.pulse_left[button]

    # ------------------------------------------------------------------ 观测
    def observation_features(self) -> np.ndarray:
        """4 维解码器状态，拼在观测末尾（策略据此知道自己是否在按住/蓄力）。"""
        st = self.state
        return np.array(
            [
                st.jump_left / 24.0,
                st.attack_left / max(1, self.cfg.charge_frames),
                st.cast_left / max(1, self.cfg.heal_frames),
                1.0 if st.jump_left > 0 else 0.0,
            ],
            dtype=np.float32,
        )

    @property
    def n_observation_features(self) -> int:
        return 4
