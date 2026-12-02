"""宏动作策略的构建与热启动。

三种来源，按优先级：
    1. 当前产物目录已有同形状权重      -> 续训
    2. 配置了 [model].warm_start        -> 从旧 368 维 MLP 迁移（shared/critic 复用，
       新增的 4 维观测列置零，7 个动作头随机初始化）
    3. 都没有                            -> 随机初始化
"""
from __future__ import annotations

from pathlib import Path

import torch

from hk_rl.actions import HEAD_SIZES
from hk_rl.macro_policy import MacroActorCritic


def load_state_dict_from(path: Path, device) -> dict:
    checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def warm_start_from_mlp(model, state: dict) -> str:
    """把旧 MLP 的 shared/critic 搬进 7 头模型；新增观测列置零。"""
    target = model.state_dict()
    patched: dict[str, torch.Tensor] = {}
    widened = 0

    for key, value in target.items():
        if key == "shared.0.weight" and key in state:
            old = state[key]
            if tuple(old.shape) == tuple(value.shape):
                patched[key] = old
                continue
            merged = value.clone().zero_()
            cols = min(old.shape[1], value.shape[1])
            merged[:, :cols] = old[:, :cols]
            widened = value.shape[1] - cols
            patched[key] = merged
        elif key in state and tuple(state[key].shape) == tuple(value.shape):
            patched[key] = state[key]
        else:
            # 新动作头 / 形状不符的键：保持随机初始化
            patched[key] = value

    model.load_state_dict(patched, strict=True)
    return (
        f"从 MLP 热启动：shared/critic 复用，新增 {widened} 维观测列置零，"
        f"{len(model.heads)} 个动作头随机初始化"
    )


def build_macro_agent(cfg, input_dim: int, device, *, fresh: bool):
    from Python.Src.Utils.NeuralNetUtilities import NeuralNetUtilities

    from hk_rl.ppo import PPOTrainer

    ppo = cfg["ppo"]
    model = MacroActorCritic(input_dim, HEAD_SIZES).to(device)
    trainer = PPOTrainer(
        model,
        lr=float(ppo["lr"]),
        gamma=float(ppo["gamma"]),
        k_epochs=int(ppo["k_epochs"]),
        eps_clip=float(ppo["eps_clip"]),
        mini_batch_size=int(ppo["mini_batch_size"]),
        device=device,
        ent_coef=float(ppo.get("ent_coef", 0.01)),
    )

    if fresh:
        return model, trainer, False

    # 1) 续训：直接读权重。
    #    不用 NeuralNetUtilities.load_model —— 它会无条件索引 optimizer_state_dict，
    #    而行为克隆生成的 checkpoint 只有 model_state_dict，会抛 KeyError。
    ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / "HK_Model.pth"
    if ckpt_path.is_file():
        try:
            state = load_state_dict_from(ckpt_path, device)
            if tuple(state["shared.0.weight"].shape) == tuple(model.shared[0].weight.shape):
                model.load_state_dict(state, strict=True)
                print(f"⚠️  续训：从 {ckpt_path.name} 加载（{model.shared[0].weight.shape[1]} 维）")
                return model, trainer, True
        except (KeyError, RuntimeError) as exc:
            print(f"⚠️  续训跳过（{type(exc).__name__}: {exc}）")

    # 2) 从旧 MLP 热启动
    warm = (cfg.get("model") or {}).get("warm_start")
    if warm:
        path = Path(warm)
        if not path.is_absolute():
            path = Path(cfg["_wb_root"]) / path
        if not path.is_file():
            raise SystemExit(f"❌ [model].warm_start 指向的权重不存在：{path}")
        state = load_state_dict_from(path, device)
        note = warm_start_from_mlp(model, state)
        print(f"⚠️  {note}")
        return model, trainer, True

    return model, trainer, False
