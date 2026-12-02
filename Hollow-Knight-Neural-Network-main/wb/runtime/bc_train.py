#!/usr/bin/env python
"""把旧 MLP 策略蒸馏到 7 头宏动作策略上（行为克隆初始化）。

映射规则（用概率做方向判定，避免左右同时按下时丢信息）：
    move  : p(L)>p(R) 且 p(L)>0.5 -> 左；反之右；否则不动
    aim   : p(U)>p(D) 且 p(U)>0.5 -> 上；反之 下；否则无
    jump  : 采样的跳跃位为 1 -> 中跳（8 帧）
    dash  : 采样的冲刺位
    attack: 攻击位为 1 -> 冲刺斩（同时冲刺）或普通挥刀
    cast  : 施法位为 1 -> 点按

用法（wb 下）：
    venv\\Scripts\\python.exe runtime/bc_train.py --data runs/bc_data_xxx.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402


def build_labels(probs: np.ndarray) -> np.ndarray:
    """把 9 个伯努利概率映射成 7 个头的类别标签。"""
    n = probs.shape[0]
    labels = np.zeros((n, 7), dtype=np.int64)

    p_left, p_right = probs[:, 3], probs[:, 4]
    labels[:, 0] = np.where(p_left > p_right, 1, 2)
    labels[:, 0][np.maximum(p_left, p_right) <= 0.5] = 0

    p_up, p_down = probs[:, 1], probs[:, 2]
    labels[:, 1] = np.where(p_up > p_down, 1, 2)
    labels[:, 1][np.maximum(p_up, p_down) <= 0.5] = 0

    # 事件类必须**按概率采样**，不能用 p>0.5 阈值：阈值会把频率系统性放大
    # （实测教师冲刺 54% -> 标签 75%、攻击 51% -> 66%），再叠加宏动作的按住时长，
    # 角色会一直在冲刺和滞空，根本没机会站定挥刀。
    rng = np.random.default_rng(20261129)
    jump = rng.random(n) < probs[:, 5]
    # 跳跃用**短跳（2 帧）**：教师平均只按 1.2 帧，给 8 帧中跳会让滞空时间翻 6 倍。
    labels[:, 2] = np.where(jump, 1, 0)
    labels[:, 3] = 0                              # 二段跳：教师没有这个概念
    labels[:, 4] = (rng.random(n) < probs[:, 6]).astype(np.int64)

    attack = rng.random(n) < probs[:, 7]
    # 冲刺斩一律降级为普通挥刀（BC 学出 43% 冲刺斩后角色疯狂冲刺送死）
    labels[:, 5] = np.where(attack, 1, 0)  # 1=slash
    labels[:, 6] = np.where(rng.random(n) < probs[:, 8], 1, 0)  # 点按
    return labels


def main(argv=None) -> int:
    cfg = cfgmod.load_config()
    cfgmod.ensure_project(cfg)

    import torch
    import torch.nn.functional as F

    from hk_rl.actions import HEAD_SIZES
    from hk_rl.macro_agent import load_state_dict_from, warm_start_from_mlp
    from hk_rl.macro_policy import MacroActorCritic

    parser = argparse.ArgumentParser(description="行为克隆初始化")
    parser.add_argument("--data", required=True)
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--out", default=None, help="输出 checkpoint，默认 wb/checkpoints_macro/weights/HK_Model.pth")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val", type=float, default=0.1)
    args = parser.parse_args(argv)

    data = np.load(args.data)
    obs = data["obs"].astype(np.float32)
    probs = data["probs"].astype(np.float32)
    print(f"样本 {obs.shape[0]} 条，观测 {obs.shape[1]} 维")

    extra = 4
    obs_dim = obs.shape[1] + extra
    model = MacroActorCritic(obs_dim, HEAD_SIZES)

    teacher_path = Path(args.teacher or (Path(cfg["_wb_root"]) / "checkpoints" / "weights" / "HK_Model.pth"))
    note = warm_start_from_mlp(model, load_state_dict_from(teacher_path, "cpu"))
    print(f"躯干初始化：{note}")

    labels = build_labels(probs)
    for i, name in enumerate(("move", "aim", "jump", "djump", "dash", "attack", "cast")):
        vals, counts = np.unique(labels[:, i], return_counts=True)
        dist = {int(v): f"{c / len(labels):.0%}" for v, c in zip(vals, counts)}
        print(f"  {name:6s} 标签分布 {dist}")

    n = len(obs)
    idx = np.random.permutation(n)
    split = int(n * (1 - args.val))
    train_idx, val_idx = idx[:split], idx[split:]

    x_all = torch.as_tensor(obs)
    y_all = torch.as_tensor(labels)

    def batch_obs(rows):
        # 末尾 4 维是解码器状态，BC 阶段没有按住，填 0
        return torch.cat([x_all[rows], torch.zeros(len(rows), extra)], dim=1)

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(train_idx)
        total, seen = 0.0, 0
        for start in range(0, len(perm), args.batch):
            rows = perm[start:start + args.batch]
            xb, yb = batch_obs(rows), y_all[rows]
            logits = [head(model.shared(xb)) for head in model.heads]
            loss = sum(F.cross_entropy(logits[i], yb[:, i]) for i in range(7))
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += float(loss) * len(rows)
            seen += len(rows)

        model.eval()
        with torch.no_grad():
            xv = batch_obs(val_idx)
            logits = [head(model.shared(xv)) for head in model.heads]
            acc = [(logits[i].argmax(-1) == y_all[val_idx][:, i]).float().mean().item() for i in range(7)]
            val_loss = sum(float(F.cross_entropy(logits[i], y_all[val_idx][:, i])) for i in range(7))
        names = ("move", "aim", "jump", "djump", "dash", "attack", "cast")
        acc_text = " ".join(f"{n}={a:.0%}" for n, a in zip(names, acc))
        print(f"epoch {epoch}: train_loss={total / max(1, seen):.3f} val_loss={val_loss:.3f} | {acc_text}")

    # 默认写到宏阶段目录；绝不能用 cfg["paths"]["checkpoint_dir"]，那是旧阶段的 70% 权重目录
    out = Path(args.out) if args.out else (
        Path(cfg["_wb_root"]) / "checkpoints_macro" / "weights" / "HK_Model.pth"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, out)
    print(f"\n已保存热启动权重 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
