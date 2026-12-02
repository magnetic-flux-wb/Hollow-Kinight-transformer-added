#!/usr/bin/env python
"""Phase 0：独立评估（不进 PPO、不写 stats、不覆盖权重）。

用法：
    python runtime/eval.py \
        --checkpoint checkpoints/weights/HK_Model.pth \
        --episodes 20 --deterministic \
        --out runs/eval_HK_Model.json

    python runtime/eval.py --mock --episodes 2 --checkpoint checkpoints/weights/HK_Model.pth

评估与训练共用 hk_rl.episode.BattleSession 的开局/终止/有效性判定，因此：
    - 重载窗口里的 hp/bossHp 清零不会产生“幽灵局”；
    - 无效局丢弃并继续，不进入胜率统计；
    - 超时单独计数（不进入胜率分子，但计入 valid）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402
from hk_rl.episode import BattleSession, ValidationConfig, wilson_ci  # noqa: E402


class SimGamepad:
    def __init__(self, env):
        self.env = env

    def update_gamepad(self, active_actions):
        self.env.set_actions(active_actions)


def resolve_device(name: str) -> torch.device:
    name = (name or "cpu").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("⚠️ 请求了 cuda，但 torch.cuda 不可用，回退到 cpu")
        return torch.device("cpu")
    return torch.device(name)


def load_model(path: str | Path, device: torch.device, arch: str = "mlp"):
    from Python.Src.Models.ActorCritic import ActorCritic

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if "shared.0.weight" not in state:
        raise SystemExit(f"❌ {path} 不是有效的 checkpoint")
    input_dim = int(state["shared.0.weight"].shape[1])
    if str(arch).lower() == "macro":
        from hk_rl.actions import HEAD_SIZES
        from hk_rl.macro_policy import MacroActorCritic

        model = MacroActorCritic(input_dim, HEAD_SIZES)
    else:
        model = ActorCritic(input_dim, 9)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise SystemExit(f"❌ checkpoint 与当前网络不兼容：{exc}") from exc
    model.to(device)
    model.eval()
    return model, input_dim


def build_gamepad(cfg, mock_env, args):
    if mock_env is not None:
        return SimGamepad(mock_env)
    from Python.Src.Utils.VirtualGamePad import VirtualGamePad

    return VirtualGamePad()


def parse_args(argv=None):
    cfg = cfgmod.load_config()
    eval_cfg = cfg.get("eval", {})
    parser = argparse.ArgumentParser(description="Hollow Knight PPO 独立评估（Phase 0）")
    parser.add_argument("--config", help="配置文件路径，默认 wb/config.toml")
    parser.add_argument(
        "--checkpoint",
        action="append",
        help="checkpoint 路径；可重复。默认 checkpoints/weights/HK_Model.pth",
    )
    parser.add_argument("--episodes", type=int, default=int(eval_cfg.get("episodes", 20)))
    parser.add_argument("--max-attempts", type=int, default=int(eval_cfg.get("max_attempts", 40)))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--deterministic", dest="deterministic", action="store_true", help="argmax/0.5 阈值（默认）")
    group.add_argument("--sample", dest="deterministic", action="store_false", help="按概率采样")
    parser.set_defaults(deterministic=bool(eval_cfg.get("deterministic", True)))
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], help="覆盖配置")
    parser.add_argument("--mock", action="store_true", help="用 mock 模拟器评估")
    parser.add_argument("--pipe-name", help="覆盖 pipe 名称（mock 测试时避免和游戏抢管道）")
    parser.add_argument("--wait", type=float, default=None, help="等待 pipe 的秒数，默认一直等")
    parser.add_argument(
        "--reconnect-wait",
        type=float,
        default=300.0,
        help="评估中途 pipe 断开后等待重连的秒数；0 表示一直等",
    )
    parser.add_argument("--out", help="评估 JSON 输出路径")
    return parser.parse_args(argv)


def connect_pipe(pipe_name: str, timeout: float | None):
    path = rf"\\.\pipe\{pipe_name}"
    print(f"⏳ 等待 Hollow Knight 打开命名管道 {path} ...")
    started = time.time()
    while True:
        try:
            return open(path, "rb")
        except OSError as exc:
            # 游戏端的 NamedPipeServerStream 在客户端断开/重连的瞬间可能返回
            # ERROR_PIPE_BUSY / Invalid argument(22)，也可能短暂 FileNotFound(2)；
            # 这些都应该重试，而不是让 eval 直接退出。
            if timeout and time.time() - started > timeout:
                raise TimeoutError(
                    f"{timeout:.0f} 秒内没有检测到 {path}。请确认游戏/模拟器已启动，并进入 Hall of Gods。"
                ) from exc
            time.sleep(0.5)


def act(model, stacked, device, deterministic):
    with torch.inference_mode():
        x = torch.as_tensor(stacked, device=device).unsqueeze(0)
        probs = model.actor(model.shared(x))
        if deterministic:
            action = (probs > 0.5).float()
        else:
            action = torch.bernoulli(probs)
    return [i for i, flag in enumerate(action.squeeze(0).cpu().numpy()) if flag == 1]


def act_macro(model, stacked, decoder, dash_ready_flag, device, deterministic):
    """宏动作策略：取每个头的 argmax（确定性）或采样，再交给解码器。"""
    mask = decoder.mask(dash_ready=dash_ready_flag)
    with torch.inference_mode():
        x = torch.as_tensor(stacked, device=device).unsqueeze(0)
        features = model.shared(x)
        dists = model._distributions(features)
        if deterministic:
            actions = torch.stack([torch.argmax(dist.logits, dim=-1) for dist in dists], dim=-1)
        else:
            actions = torch.stack([dist.sample() for dist in dists], dim=-1)
    return decoder.decode(actions.squeeze(0).cpu().numpy(), dash_ready=dash_ready_flag)


def evaluate_checkpoint(model, input_dim, cfg, args, device, pipe, gamepad, mock_env):
    from hk_rl.obs import WindowBuilder, actions_to_vector, build_obs_spec

    val_cfg = cfg.get("validation", {})
    session = BattleSession(
        ValidationConfig(
            enabled=bool(val_cfg.get("enabled", True)),
            min_episode_steps=int(val_cfg.get("min_episode_steps", 200)),
            start_confirm_frames=int(val_cfg.get("start_confirm_frames", 10)),
            reload_gap_frames=int(val_cfg.get("reload_gap_frames", 30)),
            max_episode_steps=int(val_cfg.get("max_episode_steps", 3000)),
            require_full_hp=bool(val_cfg.get("require_full_hp", True)),
            boss_scene_hash=int(cfg["env"]["boss_scene_hash"]),
            boss_state_amount=int(cfg["env"]["boss_state_amount"]),
            fixed_dt=float(val_cfg.get("fixed_dt", 0.02)),
        )
    )
    obs_spec = build_obs_spec(cfg)
    arch = str((cfg.get("model") or {}).get("arch", "mlp")).lower()
    decoder = None
    if arch == "macro":
        from hk_rl.actions import ActionConfig, MacroDecoder

        actions_cfg = cfg.get("actions", {}) or {}
        decoder = MacroDecoder(
            ActionConfig(
                charge_frames=int(actions_cfg.get("charge_frames", 100)),
                heal_frames=int(actions_cfg.get("heal_frames", 45)),
                pulse_frames=int(actions_cfg.get("pulse_frames", 1)),
                dash_slash_fallback_to_slash=bool(
                    actions_cfg.get("dash_slash_fallback_to_slash", True)
                ),
            )
        )
    extra_obs = decoder.n_observation_features if decoder is not None else 0
    if obs_spec.flat_dim + extra_obs != input_dim:
        raise SystemExit(
            f"❌ 观测维度 {obs_spec.flat_dim + extra_obs}（{obs_spec.describe()}，arch={arch}）"
            f"与 checkpoint 输入维度 {input_dim} 不一致；"
            "请确认 checkpoint 与当前 config（model.arch / model.window / obs.use_cooldowns）匹配。"
        )
    windows = WindowBuilder(obs_spec)
    results = []
    attempts = 0
    invalid = 0
    last_actions: list[int] = []
    started_at = time.time()

    def reset():
        nonlocal last_actions
        windows.reset()
        if decoder is not None:
            decoder.reset()
        last_actions = []

    while len(results) < args.episodes and attempts < args.max_attempts:
        state = pipe.read_state()
        if state is None:
            # 游戏关闭/重开、或 mod 的 pipe server 重建时，不要直接放弃 20 局评估；
            # 丢掉当前半局，等待重连，游戏回来后从下一次完整开局继续。
            print("命名管道已关闭，等待游戏重连...")
            try:
                pipe.disconnect()
            except Exception:
                pass
            session.abort("pipe_lost")
            reset()
            try:
                pipe.pipe = connect_pipe(cfg["env"]["pipe_name"], args.reconnect_wait)
            except TimeoutError as exc:
                print(exc)
                break
            print("已重连，等待下一次完整开局")
            continue

        obs = session.observe(state, actions=last_actions)
        if obs.ended:
            attempts += 1
            result = obs.result
            if result is not None and result.valid and result.outcome in ("win", "loss", "timeout"):
                results.append(result)
                print(
                    f"  [{len(results):2d}/{args.episodes}] {result.outcome:7s} "
                    f"steps={result.steps:4d} damage={result.damage_dealt:6.1f} "
                    f"taken={result.damage_taken:4.1f} heals={result.heals} "
                    f"valid_action={1.0 - result.invalid_action_rate:.2%}"
                )
            else:
                invalid += 1
                reason = result.reason if result is not None else "unknown"
                print(f"  [无效] reason={reason}")
            reset()
            gamepad.update_gamepad([])
            continue

        if obs.skip_input:
            gamepad.update_gamepad([])
            reset()
            continue

        win = windows.push(
            state,
            prev_action=None
            if decoder is not None
            else actions_to_vector(last_actions, obs_spec.n_actions),
        )
        if decoder is not None:
            ready = float(state.get("dashCooldown") or 0.0) <= 0.0
            stacked = np.concatenate([win.flat, decoder.observation_features()])
            active = act_macro(model, stacked, decoder, ready, device, args.deterministic)
        else:
            stacked = win.flat
            active = act(model, stacked, device, args.deterministic)
        gamepad.update_gamepad(active)
        last_actions = active

    elapsed = time.time() - started_at
    wins = sum(1 for r in results if r.outcome == "win")
    losses = sum(1 for r in results if r.outcome == "loss")
    timeouts = sum(1 for r in results if r.outcome == "timeout")
    valid = len(results)
    win_rate = wins / valid if valid else 0.0
    decisive = wins / (wins + losses) if wins + losses else 0.0
    ci = wilson_ci(wins, valid)
    decisive_ci = wilson_ci(wins, wins + losses)
    summary = {
        "checkpoint": str(args.checkpoint_path),
        "episodes_requested": int(args.episodes),
        "attempts": int(attempts),
        "valid": int(valid),
        "invalid": int(invalid),
        "wins": int(wins),
        "losses": int(losses),
        "timeouts": int(timeouts),
        "win_rate": round(win_rate, 4),
        "win_rate_wilson_95": [round(ci[0], 4), round(ci[1], 4)],
        "decisive_win_rate": round(decisive, 4),
        "decisive_wilson_95": [round(decisive_ci[0], 4), round(decisive_ci[1], 4)],
        "mean_steps": round(statistics.fmean([r.steps for r in results]), 2) if results else None,
        "mean_game_time_s": round(statistics.fmean([r.game_time_s for r in results]), 2) if results else None,
        "mean_damage_dealt": round(statistics.fmean([r.damage_dealt for r in results]), 2) if results else None,
        "mean_damage_taken": round(statistics.fmean([r.damage_taken for r in results]), 2) if results else None,
        "mean_heals": round(statistics.fmean([r.heals for r in results]), 2) if results else None,
        "mean_invalid_action_rate": round(statistics.fmean([r.invalid_action_rate for r in results]), 4) if results else None,
        "elapsed_s": round(elapsed, 2),
        "deterministic": bool(args.deterministic),
        "mock": bool(args.mock),
        "per_battle": [
            {
                "outcome": r.outcome,
                "steps": r.steps,
                "game_time_s": r.game_time_s,
                "damage_dealt": r.damage_dealt,
                "damage_taken": r.damage_taken,
                "heals": r.heals,
                "start_hp": r.start_hp,
                "end_hp": r.end_hp,
                "start_boss_hp": r.start_boss_hp,
                "end_boss_hp": r.end_boss_hp,
                "invalid_action_rate": r.invalid_action_rate,
                "battle_id": r.battle_id,
            }
            for r in results
        ],
    }
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = cfgmod.load_config(args.config)
    cfgmod.ensure_project(cfg)
    if args.device:
        cfg["train"]["device"] = args.device
    device = resolve_device(cfg["train"]["device"])
    if args.pipe_name:
        cfg["env"]["pipe_name"] = args.pipe_name

    checkpoints = args.checkpoint or [str(Path(cfg["paths"]["checkpoint_dir"]) / "HK_Model.pth")]
    checkpoints = [str(Path(p)) for p in checkpoints]

    mock_env = mock_server = None
    if args.mock:
        from hk_rl.mock_pipe import MockPipeServer
        from hk_rl.sim_env import HornetSim

        mock_cfg = cfg["mock"]
        mock_env = HornetSim(
            seed=int(mock_cfg["seed"]),
            boss_state_amount=int(cfg["env"]["boss_state_amount"]),
            boss_hp=float(mock_cfg["boss_hp"]),
            max_steps=int(mock_cfg["max_steps"]),
        )
        mock_server = MockPipeServer(cfg["env"]["pipe_name"], mock_env, hz=float(mock_cfg["hz"]))
        mock_server.start()

    gamepad = build_gamepad(cfg, mock_env, args)
    from Python.Src.Data import ClientPipe

    pipe = ClientPipe.Pipe(pipe_name=cfg["env"]["pipe_name"])
    pipe.pipe = connect_pipe(cfg["env"]["pipe_name"], args.wait)

    outputs = []
    try:
        for path in checkpoints:
            print(f"\n===== 评估 {path} =====")
            model, input_dim = load_model(
                path, device, str((cfg.get("model") or {}).get("arch", "mlp"))
            )
            args.checkpoint_path = path
            summary = evaluate_checkpoint(model, input_dim, cfg, args, device, pipe, gamepad, mock_env)
            outputs.append(summary)
            print(
                f"结果：valid={summary['valid']} invalid={summary['invalid']} "
                f"胜={summary['wins']} 负={summary['losses']} 超时={summary['timeouts']} "
                f"胜率={summary['win_rate']:.1%} "
                f"(95% CI {summary['win_rate_wilson_95'][0]:.1%}–{summary['win_rate_wilson_95'][1]:.1%})"
            )
    finally:
        try:
            pipe.disconnect()
        except Exception:
            pass
        if mock_server is not None:
            mock_server.stop()
            mock_server.join(timeout=3)

    if args.out:
        out = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(checkpoints[0]).stem
        out = Path(cfg["_wb_root"]) / "runs" / f"eval_{stamp}_{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = outputs[0] if len(outputs) == 1 else {"results": outputs}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n评估结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
