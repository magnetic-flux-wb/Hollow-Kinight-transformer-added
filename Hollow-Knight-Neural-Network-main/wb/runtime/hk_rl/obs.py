"""滑动窗口构建（train / eval / check 共用）。

背景
----
上游把「帧堆叠」在 ``main.py``、``train.py``、``eval.py`` 各写了一遍。换成更长
窗口后，任何一处漏改都会产生「训练 K=32、评估 K=4」这类**不报错的静默错误**，
评估结果会直接失去意义。所以窗口逻辑统一放到这里。

与上游行为的等价性
------------------
- 开局用首帧填满窗口（与 ``frame_stack = [data] * NUM_FRAMES`` 一致），
  但只把最后一帧标记为有效，便于后续 Transformer 屏蔽填充位；
  对 MLP 用的 ``Window.flat`` 没有任何影响。
- 之后每帧追加、超出窗口就丢最旧的一帧。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .features import FeatureBuilder, Frame, ObsSpec, one_hot


def actions_to_vector(active, n_actions: int = 9) -> np.ndarray:
    """把 ``[3, 7]`` 这类动作索引转成 9 维多热向量。"""
    vec = np.zeros(int(n_actions), dtype=np.float32)
    for index in active or ():
        index = int(index)
        if 0 <= index < int(n_actions):
            vec[index] = 1.0
    return vec


def _as_action_vector(prev_action, n_actions: int) -> np.ndarray:
    if prev_action is None:
        return np.zeros(int(n_actions), dtype=np.float32)
    if hasattr(prev_action, "detach"):  # torch.Tensor，避免在 obs 里硬依赖 torch
        prev_action = prev_action.detach().cpu().numpy()
    arr = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if arr.size != int(n_actions):
        raise ValueError(
            f"prev_action 应为 {n_actions} 维多热向量（可用 actions_to_vector 转换），实际 {arr.size} 维"
        )
    return arr


@dataclass
class Window:
    """一个滑动窗口快照。"""

    cont: np.ndarray      # (K, cont_dim) float32
    boss_id: np.ndarray   # (K,) int64
    prev_act: np.ndarray  # (K, n_actions) float32
    mask: np.ndarray      # (K,) bool，True = 真实帧，False = 开局填充
    flat: np.ndarray      # (K * frame_dim,) float32，供 MLP / 旧 checkpoint 使用

    def tensor(self, device):
        """P3（Transformer）用；P1 暂未使用。"""
        import torch

        return (
            torch.as_tensor(self.cont, device=device),
            torch.as_tensor(self.boss_id, device=device),
            torch.as_tensor(self.prev_act, device=device),
            torch.as_tensor(self.mask, device=device),
        )


class WindowBuilder:
    """有状态滑动窗口。每局开局/结束/重载都要 ``reset()``。"""

    def __init__(self, spec: ObsSpec):
        self.spec = spec
        self.builder = FeatureBuilder(spec)
        self._frames: deque[Frame] = deque(maxlen=spec.window)
        self._acts: deque[np.ndarray] = deque(maxlen=spec.window)
        self._valid: deque[bool] = deque(maxlen=spec.window)

    # ------------------------------------------------------------------ 生命周期
    def reset(self) -> None:
        self._frames.clear()
        self._acts.clear()
        self._valid.clear()
        self.builder.reset()

    @property
    def window(self) -> int:
        return self.spec.window

    # ------------------------------------------------------------------ 主入口
    def push(self, state: dict, prev_action=None) -> Window:
        """推进一帧并返回当前窗口。

        ``prev_action`` 是**上一步**发出的动作（9 维多热或 torch 张量）；
        窗口里第 t 帧携带的正是 a_{t-1}，这样模型才能区分「我主动起跳」和
        「我被击飞」。
        """
        frame = self.builder(state)
        action = _as_action_vector(prev_action, self.spec.n_actions)

        if not self._frames:
            # 与上游一致：开局用首帧填满窗口
            for _ in range(self.spec.window - 1):
                self._frames.append(frame)
                self._acts.append(np.zeros(self.spec.n_actions, dtype=np.float32))
                self._valid.append(False)

        self._frames.append(frame)
        self._acts.append(action)
        self._valid.append(True)
        return self._snapshot()

    # ------------------------------------------------------------------ 内部
    def _snapshot(self) -> Window:
        frames = list(self._frames)
        cont = np.stack([frame.cont for frame in frames]).astype(np.float32, copy=False)
        boss_id = np.array([frame.boss_id for frame in frames], dtype=np.int64)
        prev_act = np.stack(list(self._acts)).astype(np.float32, copy=False)
        mask = np.array(list(self._valid), dtype=bool)

        flat = np.concatenate(
            [np.concatenate([frame.cont, one_hot(frame.boss_id, self.spec.n_boss_states)]) for frame in frames]
        ).astype(np.float32, copy=False)

        return Window(cont=cont, boss_id=boss_id, prev_act=prev_act, mask=mask, flat=flat)


def build_obs_spec(cfg: dict) -> ObsSpec:
    """从 wb/config.toml 的 [env] / [model] / [obs] 构造观测规格。

    兼容旧配置：没有 [model] / [obs] 时，等价于「4 帧 + 无额外字段」，即上游行为。
    """
    env = cfg.get("env", {}) or {}
    model = cfg.get("model", {}) or {}
    obs = cfg.get("obs", {}) or {}

    fallback_window = int(env.get("num_frames", 4) or 4)
    window = int(model.get("window", 0) or 0) or fallback_window

    return ObsSpec(
        n_boss_states=int(env.get("boss_state_amount", 77)),
        window=max(1, window),
        n_actions=int(model.get("n_actions", 9) or 9),
        use_cooldowns=bool(obs.get("use_cooldowns", False)),
        derived_timers=bool(obs.get("derived_timers", False)),
    )
