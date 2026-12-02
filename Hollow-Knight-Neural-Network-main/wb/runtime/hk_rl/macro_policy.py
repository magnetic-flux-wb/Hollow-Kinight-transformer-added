"""7 头宏动作策略。

躯干结构刻意与上游 ``ActorCritic`` 保持一致（shared: Linear→ReLU→Linear→ReLU，
critic: Linear→1），这样旧 368 维权重的 ``shared.*`` / ``critic.*`` 可以**按键名直接复用**，
只有动作头是新的。

动作头：
    move(3) aim(3) jump(5) double_jump(2) dash(2) attack(7) cast(3)

log_prob / entropy 只对**未被 mask** 的头求和：当某个按钮正在被按住时，对应的头本帧
不可选，不应该让策略为它承担梯度。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from hk_rl.actions import ATK_CYCLONE, ATK_GREAT, CAST_HOLD


class MacroActorCritic(nn.Module):
    is_macro = True

    def __init__(self, input_dim: int, head_sizes, hidden_dim: int = 256):
        super().__init__()
        self.head_sizes = tuple(int(k) for k in head_sizes)
        self.shared = nn.Sequential(
            nn.Linear(int(input_dim), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.critic = nn.Sequential(nn.Linear(hidden_dim, 1))
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, k) for k in self.head_sizes])
        # 近均匀初始化：训练好的躯干输出幅度较大，随机头若用默认初始化会产生极陡的
        # logits（熵只有 1 左右），一开始就退化成几乎确定的随机策略。gain=0.01
        # 让初始策略接近均匀，探索更充分。
        for head in self.heads:
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        # 蓄力斩/旋风斩会锁定 100 帧、治疗会锁定 45 帧。近均匀初始化下这些长动作会
        # 占掉绝大部分时间（100 帧 / 每帧都能选），几乎没有探索。先验压低它们，
        # 让策略从「多动、少站桩」开始；PPO 认为有用时会自己把概率抬回来。
        with torch.no_grad():
            self.heads[5].bias[ATK_GREAT] = -4.0
            self.heads[5].bias[ATK_CYCLONE] = -4.0
            self.heads[6].bias[CAST_HOLD] = -3.0
            # 跳跃头有 4 个"跳"档位，近均匀时 80% 的决策都会起跳；每次按住 2–24 帧，
            # 落地又能立刻再跳 -> 实测 20 局里 Jump 键被按住 100% 的帧，全程滞空。
            # 把"不跳"设为默认，让策略从地面开始；PPO 认为需要跳时会自己抬回来。
            self.heads[2].bias[0] = 5.0
            self.heads[3].bias[0] = 2.0

    # ------------------------------------------------------------------ 内部
    def _distributions(self, features):
        return [Categorical(logits=head(features)) for head in self.heads]

    @staticmethod
    def _masked_log_prob(dists, actions, masks) -> torch.Tensor:
        total = torch.zeros(actions.shape[0], device=actions.device)
        for index, dist in enumerate(dists):
            total = total + dist.log_prob(actions[:, index]) * masks[:, index].to(total.dtype)
        return total

    @staticmethod
    def _masked_entropy(dists, masks) -> torch.Tensor:
        total = torch.zeros(masks.shape[0], device=masks.device)
        for index, dist in enumerate(dists):
            total = total + dist.entropy() * masks[:, index].to(total.dtype)
        return total

    # ------------------------------------------------------------------ 接口
    def act(self, state, mask=None):
        features = self.shared(state)
        dists = self._distributions(features)
        actions = torch.stack([dist.sample() for dist in dists], dim=-1)

        if mask is None:
            masks = torch.ones_like(actions, dtype=torch.bool)
        else:
            masks = mask.to(torch.bool).unsqueeze(0).expand_as(actions)

        log_prob = self._masked_log_prob(dists, actions, masks)
        value = self.critic(features)
        return actions, log_prob, value

    def evaluate(self, state, action, mask=None):
        features = self.shared(state)
        dists = self._distributions(features)
        action = action.long()
        if mask is None:
            masks = torch.ones_like(action, dtype=torch.bool)
        else:
            masks = mask.to(torch.bool)
        log_prob = self._masked_log_prob(dists, action, masks)
        entropy = self._masked_entropy(dists, masks)
        value = self.critic(features)
        return log_prob, value, entropy

    def get_value(self, state):
        return self.critic(self.shared(state))
