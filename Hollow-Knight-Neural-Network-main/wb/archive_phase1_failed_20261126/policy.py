"""Phase 1: factorized actor-critic policy.

动作空间（不再用 9 个独立 Bernoulli）：
    move   : 3 类  {none, left, right}
    aim    : 3 类  {forward, up, down}      # 上/下同时决定攻击方向
    buttons: 4 个 Bernoulli {jump, dash, attack, cast}

动作向量固定 6 维：
    [move_idx, aim_idx, jump, dash, attack, cast]

这样不会再出现 Left+Right / Up+Down 同时按；Idle 死位也不存在（move=none 且
按钮全 0 就是 no-op）。cast 在训练循环里还会根据 hp/soul/canFocus 触发“治疗宏”，
见 train.py。

为了兼容 Phase 0 的 HK_Model.pth：新 policy 保留相同的 shared trunk 形状
(input_dim -> hidden -> hidden)，load_factorized() 会只加载 shared.* 权重，
move/aim/button/critic 头重新初始化。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

HIDDEN_DIM = 256
MOVE_CLASSES = 3
AIM_CLASSES = 3
N_BUTTONS = 4
ACTION_DIM = 2 + N_BUTTONS  # [move, aim, jump, dash, attack, cast]

# 动作向量的列下标
COL_MOVE = 0
COL_AIM = 1
COL_JUMP = 2
COL_DASH = 3
COL_ATTACK = 4
COL_CAST = 5


class FactorizedActorCritic(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)

        self.shared = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.move_head = nn.Linear(self.hidden_dim, MOVE_CLASSES)
        self.aim_head = nn.Linear(self.hidden_dim, AIM_CLASSES)
        self.button_head = nn.Linear(self.hidden_dim, N_BUTTONS)
        self.critic = nn.Linear(self.hidden_dim, 1)

    # ------------------------------------------------------------ 前向
    def _heads(self, state: torch.Tensor):
        h = self.shared(state)
        move_logits = self.move_head(h)
        aim_logits = self.aim_head(h)
        button_probs = torch.sigmoid(self.button_head(h))
        value = self.critic(h)
        return move_logits, aim_logits, button_probs, value

    # ------------------------------------------------------------ 采样/评估
    def act(self, state: torch.Tensor, deterministic: bool = False):
        move_logits, aim_logits, button_probs, value = self._heads(state)
        move_dist = Categorical(logits=move_logits)
        aim_dist = Categorical(logits=aim_logits)
        button_dist = Bernoulli(button_probs)

        if deterministic:
            move = move_logits.argmax(dim=-1)
            aim = aim_logits.argmax(dim=-1)
            buttons = (button_probs > 0.5).float()
        else:
            move = move_dist.sample()
            aim = aim_dist.sample()
            buttons = button_dist.sample()

        log_prob = (
            move_dist.log_prob(move)
            + aim_dist.log_prob(aim)
            + button_dist.log_prob(buttons).sum(dim=-1)
        )
        action = torch.cat(
            [move.to(torch.float32).unsqueeze(-1), aim.to(torch.float32).unsqueeze(-1), buttons],
            dim=-1,
        )
        return action, log_prob, value

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        move_logits, aim_logits, button_probs, value = self._heads(state)
        action = action.to(torch.float32)
        move = action[:, COL_MOVE].to(torch.long)
        aim = action[:, COL_AIM].to(torch.long)
        buttons = action[:, COL_JUMP:COL_CAST + 1]

        move_dist = Categorical(logits=move_logits)
        aim_dist = Categorical(logits=aim_logits)
        button_dist = Bernoulli(button_probs)

        log_prob = (
            move_dist.log_prob(move)
            + aim_dist.log_prob(aim)
            + button_dist.log_prob(buttons).sum(dim=-1)
        )
        entropy = (
            move_dist.entropy()
            + aim_dist.entropy()
            + button_dist.entropy().sum(dim=-1)
        )
        return log_prob, value, entropy

    def get_value(self, state: torch.Tensor):
        h = self.shared(state)
        return self.critic(h)

    # ------------------------------------------------------------ 动作 -> 手柄
    @staticmethod
    def to_gamepad(action: torch.Tensor | list[float] | Any) -> list[int]:
        """把 6 维动作转成 VirtualGamePad 的 active index 列表。

        VirtualGamePad 索引：
            0 Idle(无效), 1 Up(aim up), 2 Down(aim down), 3 Left, 4 Right,
            5 Jump, 6 Dash, 7 Attack, 8 Cast
        """
        if isinstance(action, torch.Tensor):
            values = action.detach().cpu().tolist()
        else:
            values = list(action)
        move = int(round(float(values[COL_MOVE])))
        aim = int(round(float(values[COL_AIM])))
        jump, dash, attack, cast = (float(v) > 0.5 for v in values[COL_JUMP:COL_CAST + 1])

        active: list[int] = []
        if move == 1:
            active.append(3)
        elif move == 2:
            active.append(4)
        if aim == 1:
            active.append(1)
        elif aim == 2:
            active.append(2)
        if jump:
            active.append(5)
        if dash:
            active.append(6)
        if attack:
            active.append(7)
        if cast:
            active.append(8)
        return active


def _load_checkpoint(path: str | Path) -> dict:
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint
    if isinstance(checkpoint, dict):
        return {"model_state_dict": checkpoint}
    raise ValueError(f"{path} 不是有效的 checkpoint")


def load_factorized(
    model: FactorizedActorCritic,
    optimizer,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> str:
    """加载新/旧 checkpoint。

    返回：
        "loaded"      新格式，完整加载（含 optimizer）
        "warm_start"  Phase 0 旧格式，只加载 shared.*，头重新初始化
        "fresh"       文件不存在或完全不兼容
    """
    file = Path(path)
    if not file.is_file():
        print(f"⚠️ {file} 不存在，网络从随机初始化开始")
        return "fresh"

    try:
        checkpoint = _load_checkpoint(file)
    except Exception as exc:
        print(f"⚠️ checkpoint 无法读取（{exc}），从头开始")
        return "fresh"

    state = checkpoint["model_state_dict"]
    model_state = model.state_dict()
    same_keys = set(state) == set(model_state)
    compatible = same_keys and all(
        torch.is_tensor(state[key]) and state[key].shape == model_state[key].shape
        for key in model_state
    )

    if compatible:
        model.load_state_dict(state)
        model.to(device)
        try:
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (ValueError, KeyError) as exc:
            print(f"⚠️ 优化器状态无法恢复（{exc}），只恢复网络权重")
        print(f"💾 已加载 Phase 1 checkpoint：{file}")
        return "loaded"

    # Phase 0 旧模型：shared.0 / shared.2 形状一致，只热启动 trunk
    trunk = {
        key: value
        for key, value in state.items()
        if key.startswith("shared.") and key in model_state and model_state[key].shape == value.shape
    }
    if trunk:
        missing = model.load_state_dict(trunk, strict=False)
        model.to(device)
        print(
            f"♻️ 从 Phase 0 checkpoint 热启动 shared trunk（{len(trunk)} 个张量）；"
            f"move/aim/button/critic 头重新初始化"
        )
        if missing.missing_keys:
            print(f"   未加载（预期为新头）：{len(missing.missing_keys)} 个 key")
        return "warm_start"

    print(f"⚠️ {file} 与当前 policy 不兼容，网络从随机初始化开始")
    return "fresh"
