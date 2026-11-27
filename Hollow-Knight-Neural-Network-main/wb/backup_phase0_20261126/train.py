#!/usr/bin/env python
"""Hollow Knight PPO 训练入口（wb 环境）。

既可以被网页控制台以外部控制对象调用（推荐），也可以直接在终端运行。

与上游 Python/main.py 相比的关键差异：
  1. 上游 main.py 里 is_training 恒为 False，PPO 永远不会更新；这里默认开启训练。
  2. 所有落盘都重定向到 wb/checkpoints、wb/assets、wb/logs，不碰原项目目录。
  3. 支持 CPU/CUDA、断点续训、周期存档、episode 级指标日志。
  4. 终端模式带实时仪表盘；网页模式由 web_console.py 注入 TrainerControl。
  5. 记录每局结局（胜/负/超时）与滚动胜率，写 TensorBoard 与 metrics.jsonl。
  6. --mock 用命名管道模拟器跑通整条链路，无游戏也能验证环境。
  7. Ctrl+C / 游戏退出 / 控制台 q 都会自动保存权重、统计与曲线。
  8. 场景守卫：每帧校验 bossScene/bossStateAmount，离开 GG_Hornet_1 就松键、
     丢弃本局并暂停训练，绝不把诸神堂/别的 boss 房的数据送进 PPO。

用法：
    python runtime/train.py                   # 终端模式（需游戏）
    python runtime/train.py --mock            # 终端模式，无游戏自检
    python runtime/train.py --dry-run         # 连游戏但只观察
    python runtime/web_console.py             # 网页控制台（推荐）
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402
from hk_rl import redirect  # noqa: E402
from hk_rl.control import TrainerControl  # noqa: E402
from hk_rl.dashboard import Dashboard  # noqa: E402
from hk_rl.scene_guard import describe_scene, is_target_state  # noqa: E402
from hk_rl.tb import TBLogger, ensure_server, open_browser  # noqa: E402

ACTION_NAMES = ["Idle", "Up", "Down", "Left", "Right", "Jump", "Dash", "Attack", "Cast"]


# --------------------------------------------------------------------------- 工具
class RunLogger:
    def __init__(self, log_dir: Path, name: str):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = Path(log_dir) / f"{name}_{stamp}.log"
        self.jsonl = Path(log_dir) / f"{name}_{stamp}.jsonl"
        self._fh = open(self.path, "a", encoding="utf-8")
        # 终端仪表盘或网页控制台启用时设为 control.note，日志改走消息区
        self.notify = None

    def info(self, message: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        if self.notify is None:
            print(line, flush=True)
        else:
            self.notify(line)
        self._fh.write(line + "\n")
        self._fh.flush()

    def metric(self, record: dict) -> None:
        with open(self.jsonl, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


class SimGamepad:
    """模拟模式：把智能体的动作直接交给模拟器。"""

    def __init__(self, env):
        self.env = env
        self.frames = 0

    def update_gamepad(self, active_actions):
        self.frames += 1
        self.env.set_actions(active_actions)


class RecordingGamepad:
    """只观察模式：不做任何输入，只统计动作分布。"""

    def __init__(self):
        self.frames = 0
        self.hits = [0] * 9

    def update_gamepad(self, active_actions):
        self.frames += 1
        for index in active_actions:
            if 0 <= index < len(self.hits):
                self.hits[index] += 1


def resolve_device(name: str) -> torch.device:
    name = (name or "cpu").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("⚠️ 请求了 cuda，但 torch.cuda 不可用，回退到 cpu")
        return torch.device("cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_gamepad(cfg, args, mock_env):
    if mock_env is not None:
        return SimGamepad(mock_env)
    if args.dry_run:
        print("👀 dry-run：已启用只观察手柄，不会向游戏发送按键")
        return RecordingGamepad()
    try:
        from Python.Src.Utils.VirtualGamePad import VirtualGamePad

        pad = VirtualGamePad()
        print("🎮 已创建 ViGEmBus 虚拟手柄")
        return pad
    except Exception as exc:  # 驱动缺失、vgamepad 导入失败等
        print(f"⚠️ 虚拟手柄不可用（{exc}）")
        print("   已自动切换为只观察模式；真实训练请先安装 ViGEmBus 驱动。")
        return RecordingGamepad()


def connect_pipe(pipe_name: str, timeout: float | None):
    path = rf"\\.\pipe\{pipe_name}"
    print(f"⏳ 等待 Hollow Knight 打开命名管道 {path} ...")
    started = time.time()
    while True:
        try:
            return open(path, "rb")
        except FileNotFoundError:
            if timeout and time.time() - started > timeout:
                raise TimeoutError(
                    f"{timeout:.0f} 秒内没有检测到 {path}。\n"
                    "请确认：1) 游戏已启动；2) BepInEx 已加载 DataExtractor；"
                    "3) 已进入 Hall of Gods 的 Hornet Protector 场景。"
                )
            time.sleep(0.5)
        except PermissionError:
            time.sleep(0.5)


def build_agent(cfg, input_dim: int, device: torch.device, *, fresh: bool):
    from Python.Src.Models.ActorCritic import ActorCritic
    from Python.Src.Utils.NeuralNetUtilities import NeuralNetUtilities
    from hk_rl.ppo import PPOTrainer

    ppo = cfg["ppo"]
    model = ActorCritic(input_dim, 9).to(device)
    trainer = PPOTrainer(
        model,
        lr=float(ppo["lr"]),
        gamma=float(ppo["gamma"]),
        k_epochs=int(ppo["k_epochs"]),
        eps_clip=float(ppo["eps_clip"]),
        mini_batch_size=int(ppo["mini_batch_size"]),
        device=device,
    )
    if fresh:
        return model, trainer, False
    try:
        loaded = NeuralNetUtilities.load_model(model, trainer.optimizer)
    except RuntimeError as exc:
        raise SystemExit(
            f"❌ 预训练权重与当前输入维度不兼容：{exc}\n"
            f"   当前输入维度 {input_dim}；预训练权重需要 368（bossStateAmount=77）。\n"
            "   如果游戏版本/BOSS 不同导致 bossStateAmount 变化，请用 --fresh 从头训练，\n"
            "   或调整 config.toml 里的 [env].boss_state_amount。"
        )
    return model, trainer, loaded


# --------------------------------------------------------------------------- 主循环
def train_loop(cfg, args, device, gamepad, pipe, control: TrainerControl, tb: TBLogger, logger) -> dict:
    from Python.Src.Data.DataHandler import DataHandler
    from Python.Src.Data.RolloutBuffer import RolloutBuffer
    from Python.Src.Utils.FileUtilities import FileUtilities
    from Python.Src.Utils.NeuralNetUtilities import NeuralNetUtilities
    from Python.Src.Utils.StatsUtilities import StatsUtilities

    num_frames = int(cfg["env"]["num_frames"])
    boss_hash = int(cfg["env"]["boss_scene_hash"])
    boss_state_amount = int(cfg["env"]["boss_state_amount"])
    train_cfg = cfg["train"]

    update_timestep = int(args.update_timestep or train_cfg["update_timestep"])
    save_interval = int(args.save_interval or train_cfg["save_interval"])
    max_frames_arg = args.max_frames if args.max_frames is not None else int(train_cfg["total_frames"])
    max_frames = max_frames_arg if max_frames_arg > 0 else None
    max_episodes = int(getattr(args, "max_episodes", 0) or 0)
    max_steps = int(getattr(args, "max_steps", 0) or 0)
    plot_interval = max(1, int(train_cfg["plot_interval"]))
    stats_interval = max(1, int(train_cfg["stats_interval"]))
    training_enabled = bool(train_cfg["enabled"])

    frame_stack = deque(maxlen=num_frames)
    rollout = RolloutBuffer()

    episodes, reward_stack, episode_stats, mean_stats, best_mean_reward = FileUtilities.load_file()
    if not hasattr(reward_stack, "maxlen"):
        reward_stack = deque(list(reward_stack), maxlen=100)

    reward_history = deque((float(value) for value in list(reward_stack)[-40:]), maxlen=40)

    model = trainer = None
    prev_state = prev_data = None
    last_action = last_log_prob = last_value = None
    total_reward = 0.0
    frames = 0
    steps = 0
    started = time.time()

    action_counts = [0] * 9
    episode_frames = 0
    dropped_episodes = 0
    was_in_target = False

    # 本次运行的胜负统计
    wins = losses = timeouts = 0
    recent_outcomes: deque[str] = deque(maxlen=100)
    action_fractions: dict[str, float] = {}

    def save_all(reason: str) -> None:
        if model is None or trainer is None:
            return
        NeuralNetUtilities.save_model(model, trainer.optimizer)
        FileUtilities.save_file(
            "stats.pkl", episodes, reward_stack, episode_stats, mean_stats, best_mean_reward
        )
        if episode_stats:
            StatsUtilities.plot_graph(episode_stats, mean_stats)
        logger.info(f"💾 已保存（{reason}，episode={episodes}，frames={frames}）")

    logger.info("=" * 70)
    logger.info("Hollow Knight PPO 训练环境（wb）")
    logger.info(f"项目根目录 : {cfg['project_root']}")
    logger.info(f"配置       : {cfg['_config_path']}")
    logger.info(f"权重目录   : {cfg['paths']['checkpoint_dir']}")
    logger.info(f"日志       : {logger.path}")
    logger.info(f"TensorBoard: {tb.run_dir}")
    logger.info("=" * 70)
    logger.info(
        f"继续训练：episode={episodes} 最近记录={len(reward_stack)} 最佳均值={best_mean_reward:.2f}"
        f" | 设备={device} | 训练={'开' if training_enabled else '关'} | 更新间隔={update_timestep}"
    )
    if not control.state.get("mode") == "web":
        logger.info("控制台热键：p 暂停/继续 | s 立即保存 | t TensorBoard | +/- 学习率 | h 帮助 | q 保存退出")

    control.update(
        status="训练中",
        device=str(device),
        update_timestep=update_timestep,
        max_episodes=max_episodes,
        episode=episodes,
        best_reward=None if best_mean_reward == -float("inf") else best_mean_reward,
        rewards=list(reward_history),
    )
    tb.text(
        "Run/config",
        json.dumps(
            {
                "project_root": cfg["project_root"],
                "device": str(device),
                "update_timestep": update_timestep,
                "save_interval": save_interval,
                "env": cfg["env"],
                "ppo": cfg["ppo"],
                "seed": cfg["train"]["seed"],
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    tb.scalar("PPO/lr", control.lr, 0)
    if best_mean_reward != -float("inf"):
        tb.scalar("Reward/best", best_mean_reward, episodes)

    try:
        while True:
            if control.consume_stop():
                logger.info("收到停止指令，保存后退出")
                break
            if max_steps and steps >= max_steps:
                logger.info(f"已达到 max_steps={max_steps}，正常停止")
                break
            if max_frames is not None and frames >= max_frames:
                logger.info(f"已达到 max_frames={max_frames}，正常停止")
                break
            if max_episodes and (wins + losses + timeouts) >= max_episodes:
                logger.info(
                    f"已达到 max_episodes={max_episodes}（胜 {wins} / 负 {losses} / 超时 {timeouts}），正常停止"
                )
                break

            new_lr = control.consume_lr()
            if new_lr is not None and trainer is not None:
                for group in trainer.optimizer.param_groups:
                    group["lr"] = new_lr
                tb.scalar("PPO/lr", new_lr, frames)
                logger.info(f"学习率调整为 {new_lr:.2e}")

            if control.consume_save():
                save_all("手动保存")

            state = pipe.read_state()
            if state is None:
                logger.info("命名管道已关闭（游戏退出或模拟数据结束）")
                break
            steps += 1

            in_target = is_target_state(state, boss_hash, boss_state_amount)

            # 网络建好后，一旦离开目标 boss 房（诸神堂 / 别的 boss 房），
            # 立即松键、丢弃本局、清空帧栈，绝不让这些帧进入 PPO。
            if model is not None and not in_target:
                if was_in_target:
                    dropped_episodes += 1
                    logger.info(
                        f"⚠️ 离开目标 BOSS 房（{describe_scene(state)}），"
                        f"已松键并丢弃本局（累计 {dropped_episodes} 局）；"
                        f"等待回到 bossScene={boss_hash}"
                    )
                was_in_target = False
                gamepad.update_gamepad([])
                total_reward = 0.0
                prev_state = None
                prev_data = None
                last_action = last_log_prob = last_value = None
                frame_stack.clear()
                action_counts = [0] * 9
                episode_frames = 0
                # 把半截 episode 在 rollout 里标成 terminal，避免 GAE 跨场景串联
                if getattr(rollout, "is_terminals", None):
                    rollout.is_terminals[-1] = True
                control.update(frames=frames, episode=episodes)
                continue

            data = DataHandler.treat_data(state)

            if model is None:
                if int(state.get("bossScene") or 0) != boss_hash:
                    continue
                amount = int(state.get("bossStateAmount") or 0)
                if amount == 0:
                    # 场景刚加载、BossSceneController 还没就绪：先等，不要用 0 建网络。
                    continue
                if amount != boss_state_amount:
                    raise SystemExit(
                        f"❌ bossStateAmount={amount}，与 config.toml 的 {boss_state_amount} 不一致。\n"
                        "   当前场景不是预期的 Hornet Protector，或游戏版本/换 BOSS 导致状态数变化。\n"
                        "   请确认进入 GG_Hornet_1；如确实换了 BOSS，请修改 [env].boss_state_amount 或 --fresh。"
                    )
                input_dim = int(DataHandler.stored_size(data) * num_frames)
                model, trainer, loaded = build_agent(cfg, input_dim, device, fresh=args.fresh)
                logger.info(
                    f"网络就绪：input_dim={input_dim} 输出=9 设备={device} "
                    f"预训练={'已加载' if loaded else '未加载'} "
                    f"bossStateAmount={amount} bossScene={state.get('bossScene')}"
                )

            if in_target:
                was_in_target = True

            if len(frame_stack) == 0:
                for _ in range(num_frames):
                    frame_stack.append(data)
            else:
                frame_stack.append(data)

            stacked = np.concatenate(frame_stack).astype(np.float32, copy=False)
            state_tensor = torch.as_tensor(stacked, device=device).unsqueeze(0)

            with torch.no_grad():
                action, log_prob, value = model.act(state_tensor)

            action_array = action.squeeze(0).cpu().numpy()
            active_actions = [i for i, flag in enumerate(action_array) if flag == 1]
            gamepad.update_gamepad(active_actions)

            # 暂停：继续推理/操作，但跳过训练与统计，保证恢复后状态连续
            if control.paused:
                prev_state = dict(state)
                prev_data = stacked.copy()
                last_action = action.squeeze(0).detach()
                last_log_prob = log_prob.squeeze(0).detach()
                last_value = value.squeeze(0).detach()
                control.update(frames=frames, episode=episodes)
                continue

            if active_actions:
                for index in active_actions:
                    action_counts[index] += 1
            else:
                action_counts[0] += 1
            episode_frames += 1

            if prev_state is not None:
                reward, done = NeuralNetUtilities.calculate_reward(prev_state, state)
                total_reward += reward

                if training_enabled:
                    rollout.push(
                        state=torch.as_tensor(prev_data, device=device),
                        action=last_action,
                        reward=float(reward),
                        is_terminal=bool(done),
                        log_prob=last_log_prob,
                        value=last_value,
                    )
                    frames += 1

                    if frames % update_timestep == 0:
                        if done:
                            next_value = torch.zeros((), device=device)
                        else:
                            with torch.no_grad():
                                next_value = model.get_value(state_tensor).squeeze().detach()
                        metrics = trainer.update(model, rollout, next_value)
                        current_loss = metrics.get("loss")
                        for key in (
                            "loss",
                            "policy_loss",
                            "value_loss",
                            "entropy",
                            "approx_kl",
                            "return_mean",
                            "advantage_mean",
                        ):
                            tb.scalar(f"PPO/{key}", metrics.get(key), frames)
                        if current_loss is not None:
                            control.push_loss(frames, current_loss)
                        if metrics.get("entropy") is not None:
                            control.push_entropy(frames, metrics["entropy"])
                        control.update(
                            loss=metrics.get("loss"),
                            policy_loss=metrics.get("policy_loss"),
                            value_loss=metrics.get("value_loss"),
                            entropy=metrics.get("entropy"),
                            return_mean=metrics.get("return_mean"),
                            lr=metrics.get("lr", control.lr),
                        )
                        logger.info(
                            f"PPO 更新 @ {frames} 帧：loss={metrics['loss']:.4f} "
                            f"entropy={metrics['entropy']:.3f} return_mean={metrics['return_mean']:.3f}"
                        )

                    if frames > 0 and frames % save_interval == 0:
                        save_all("周期存档")

                    if frames % 128 == 0:
                        control.update(frames=frames, fps=frames / max(1e-6, time.time() - started))

                if done:
                    episodes += 1
                    reward_stack.append(total_reward)
                    mean_reward = statistics.mean(reward_stack)
                    reward_history.append(float(total_reward))
                    episode_stats.append(episodes)
                    mean_stats.append(mean_reward)

                    # 结局判定：BOSS 先死 = 胜；玩家先死 = 负；其余为超时
                    if state.get("bossHp", 1) <= 0:
                        outcome = "win"
                    elif state.get("hp", 1) <= 0:
                        outcome = "loss"
                    else:
                        outcome = "timeout"
                    recent_outcomes.append(outcome)
                    if outcome == "win":
                        wins += 1
                    elif outcome == "loss":
                        losses += 1
                    else:
                        timeouts += 1
                    games = wins + losses + timeouts
                    win_rate = wins / max(1, games)
                    win_rate_100 = sum(1 for item in recent_outcomes if item == "win") / max(1, len(recent_outcomes))

                    elapsed = max(1e-6, time.time() - started)
                    fps = frames / elapsed
                    action_fractions = {
                        name: count / max(1, episode_frames)
                        for name, count in zip(ACTION_NAMES, action_counts)
                    }

                    tb.scalar("Reward/episode", total_reward, episodes)
                    tb.scalar("Reward/mean100", mean_reward, episodes)
                    tb.scalar("Train/frames", frames, episodes)
                    tb.scalar("Train/fps", fps, episodes)
                    tb.scalar("Train/episodes", episodes, episodes)
                    tb.scalar("Win/rate", win_rate, episodes)
                    tb.scalar("Win/rate_100", win_rate_100, episodes)
                    tb.scalar("Win/wins", wins, episodes)
                    for name, fraction in action_fractions.items():
                        tb.scalar(f"Actions/{name}", fraction, episodes)

                    if len(reward_stack) == reward_stack.maxlen and mean_reward > best_mean_reward:
                        best_mean_reward = mean_reward
                        NeuralNetUtilities.save_model(
                            model, trainer.optimizer, file_name="HK_Model_best.pth"
                        )
                        tb.scalar("Reward/best", best_mean_reward, episodes)
                        logger.info(f"🏆 新的最佳平均奖励：{mean_reward:.2f}")

                    logger.info(
                        f"episode {episodes}：reward={total_reward:.2f} mean={mean_reward:.2f} "
                        f"结果={outcome} 胜率={win_rate:.2%} frames={frames} ({fps:.1f} fps)"
                    )
                    logger.metric(
                        {
                            "episode": episodes,
                            "reward": round(total_reward, 4),
                            "mean_reward": round(mean_reward, 4),
                            "outcome": outcome,
                            "win_rate": round(win_rate, 4),
                            "win_rate_100": round(win_rate_100, 4),
                            "frames": frames,
                            "episode_frames": episode_frames,
                            "wall_time_s": round(elapsed, 2),
                            "boss_scene": int(state.get("bossScene") or 0),
                            "boss_state_amount": int(state.get("bossStateAmount") or 0),
                            "boss_hp": int(state.get("bossHp") or 0),
                            "actions": {name: round(value, 4) for name, value in action_fractions.items()},
                        }
                    )
                    control.push_reward(episodes, total_reward)
                    control.push_winrate(episodes, win_rate_100)
                    control.update(
                        episode=episodes,
                        reward=total_reward,
                        mean_reward=mean_reward,
                        best_reward=None if best_mean_reward == -float("inf") else best_mean_reward,
                        frames=frames,
                        fps=fps,
                        wins=wins,
                        losses=losses,
                        timeouts=timeouts,
                        win_rate=win_rate,
                        win_rate_100=win_rate_100,
                        actions=action_fractions,
                        rewards=list(reward_history),
                    )

                    if episodes % stats_interval == 0:
                        FileUtilities.save_file(
                            "stats.pkl", episodes, reward_stack, episode_stats, mean_stats, best_mean_reward
                        )
                    if episodes % plot_interval == 0:
                        StatsUtilities.plot_graph(episode_stats, mean_stats)

                    total_reward = 0.0
                    prev_state = None
                    prev_data = None
                    frame_stack.clear()
                    action_counts = [0] * 9
                    episode_frames = 0
                    continue

            prev_state = dict(state)
            prev_data = stacked.copy()
            last_action = action.squeeze(0).detach()
            last_log_prob = log_prob.squeeze(0).detach()
            last_value = value.squeeze(0).detach()

    except KeyboardInterrupt:
        logger.info("收到 Ctrl+C，保存后退出")
    finally:
        if model is not None and trainer is not None:
            save_all("退出")

    elapsed = max(1e-6, time.time() - started)
    return {
        "episodes": episodes,
        "run_episodes": wins + losses + timeouts,
        "max_episodes": max_episodes,
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "win_rate": round(wins / max(1, wins + losses + timeouts), 4),
        "dropped_episodes": dropped_episodes,
        "frames": frames,
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "fps": round(frames / elapsed, 2),
        "best_mean_reward": None if best_mean_reward == -float("inf") else round(best_mean_reward, 4),
        "device": str(device),
        "tensorboard_dir": str(tb.run_dir),
        "tb_url": control.snapshot().get("tb_url", ""),
        "mock": bool(args.mock),
    }


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Hollow Knight PPO 训练入口（wb 环境）")
    parser.add_argument("--config", help="配置文件路径，默认 wb/config.toml")
    parser.add_argument("--mock", action="store_true", help="启动命名管道模拟器，无游戏自检")
    parser.add_argument("--dry-run", action="store_true", help="连接游戏但只观察，不发送手柄输入")
    parser.add_argument("--fresh", action="store_true", help="忽略已有权重，从头开始训练")
    parser.add_argument("--no-seed", action="store_true", help="不从原项目复制预训练权重/统计")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], help="覆盖配置中的设备")
    parser.add_argument("--update-timestep", type=int, help="覆盖 PPO 更新间隔（帧）")
    parser.add_argument("--save-interval", type=int, help="覆盖周期存档间隔（帧）")
    parser.add_argument("--max-frames", type=int, help="最多训练多少帧后停止（mock 自检常用）")
    parser.add_argument("--max-episodes", type=int, help="本次最多训练多少局后停止（0/留空 = 不限制）")
    parser.add_argument("--max-steps", type=int, help="最多读取多少帧后停止（守卫测试用）")
    parser.add_argument("--mock-hall-after", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--wait", type=float, default=None, help="等待命名管道的秒数，默认一直等")
    parser.add_argument("--quiet", action="store_true", help="减少加载时的提示")
    parser.add_argument(
        "--console",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="启用/禁用交互式终端控制台（默认按配置，且只有 TTY 下生效）",
    )
    parser.add_argument(
        "--tb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="启用/禁用 TensorBoard 记录",
    )
    parser.add_argument("--tb-port", type=int, default=None, help="TensorBoard 端口，默认 6006")
    return parser.parse_args(argv)


def main(argv=None, *, control: TrainerControl | None = None) -> int:
    """运行一次训练。传入 control 时由外部（网页控制台）驱动，不启动终端仪表盘。"""
    args = parse_args(argv)
    external = control is not None

    cfg = cfgmod.load_config(args.config)
    cfgmod.ensure_project(cfg)

    seed_everything(int(cfg["train"]["seed"]))
    redirect.install(cfg, seed=not args.no_seed, verbose=not args.quiet)

    if args.device:
        cfg["train"]["device"] = args.device
    device = resolve_device(cfg["train"]["device"])

    logger = RunLogger(cfg["paths"]["log_dir"], "train")

    if control is None:
        control = TrainerControl(lr=float(cfg["ppo"]["lr"]))
    previous_mode = control.state.get("mode") or ("web" if external else "terminal")
    control.reset_for_run()
    control.update(
        status="启动中",
        run_id=datetime.now().strftime("%Y%m%d_%H%M%S"),
        device=str(device),
        mode=previous_mode,
    )

    # ------------------------------------------------------------ TensorBoard
    tb_enabled = bool(cfg["tensorboard"]["enabled"] if args.tb is None else args.tb)
    tb_dir = (Path(cfg["_wb_root"]) / cfg["tensorboard"]["logdir"]).resolve()
    run_id = control.state["run_id"]
    tb = TBLogger(tb_dir, enabled=tb_enabled, run_name=run_id)
    port = int(args.tb_port or cfg["tensorboard"]["port"])

    control.update(
        tb_run_dir=str(tb.run_dir),
        metrics_path=str(logger.jsonl),
        log_path=str(logger.path),
    )

    tb_url = ""
    if tb_enabled and cfg["tensorboard"].get("autostart", True):
        try:
            tb_url = ensure_server(tb_dir, port)
            control.update(tb_url=tb_url)
            logger.info(f"📊 TensorBoard 已启动：{tb_url}  (logdir={tb_dir})")
            if cfg["tensorboard"].get("open_browser", False):
                open_browser(tb_url)
        except Exception as exc:
            logger.info(f"⚠️ TensorBoard 未启动：{exc}")
    elif tb_enabled:
        logger.info(f"📊 TensorBoard 记录目录：{tb.run_dir}")

    def launch_tensorboard() -> str:
        nonlocal tb_url
        if not tb_enabled:
            control.note("TensorBoard 已在配置中禁用")
            return ""
        try:
            tb_url = ensure_server(tb_dir, port)
            control.update(tb_url=tb_url)
            open_browser(tb_url)
            return tb_url
        except Exception as exc:
            control.note(f"TensorBoard 启动失败：{exc}")
            return ""

    # ------------------------------------------------------------ 终端控制台（可选）
    console_enabled = bool(cfg["console"]["enabled"] if args.console is None else args.console) and not external
    dashboard = Dashboard(
        control,
        refresh_hz=float(cfg["console"]["refresh_hz"]),
        enabled=console_enabled,
        on_tensorboard=launch_tensorboard,
    )

    mock_env = None
    mock_server = None
    if args.mock:
        from hk_rl.mock_pipe import MockPipeServer
        from hk_rl.sim_env import HornetSim

        mock_cfg = cfg["mock"]
        mock_env = HornetSim(
            seed=int(mock_cfg["seed"]),
            boss_state_amount=int(cfg["env"]["boss_state_amount"]),
            boss_hp=float(mock_cfg["boss_hp"]),
            max_steps=int(mock_cfg["max_steps"]),
            hall_after_steps=int(args.mock_hall_after or 0),
        )
        mock_server = MockPipeServer(cfg["env"]["pipe_name"], mock_env, hz=float(mock_cfg["hz"]))
        mock_server.start()
        logger.info(
            f"🧪 mock 模式：模拟器已启动（boss 状态数={mock_env.boss_state_amount}，"
            f"bossHp={mock_env.boss_hp_max:.0f}，帧率={mock_cfg['hz']}）"
        )

    gamepad = build_gamepad(cfg, args, mock_env)

    # 日志走控制区：终端仪表盘或网页控制台
    logger.notify = control.note if (external or dashboard.enabled) else None
    control.update(status="等待游戏…")
    dashboard.start()

    from Python.Src.Data import ClientPipe

    pipe = ClientPipe.Pipe(pipe_name=cfg["env"]["pipe_name"])
    summary = None
    exit_code = 0
    try:
        try:
            pipe.pipe = connect_pipe(cfg["env"]["pipe_name"], args.wait)
        except TimeoutError as exc:
            logger.info(f"❌ {exc}")
            control.update(status="出错", error=str(exc), finished_at=time.time())
            exit_code = 2
        else:
            summary = train_loop(cfg, args, device, gamepad, pipe, control, tb, logger)
            control.update(
                status="已结束",
                summary=summary,
                finished_at=time.time(),
                exit_code=0,
            )
    except Exception as exc:  # 让网页控制台能看到错误
        control.update(status="出错", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        raise
    finally:
        try:
            pipe.disconnect()
        except Exception:
            pass
        if mock_server is not None:
            mock_server.stop()
            mock_server.join(timeout=3)
            if mock_server.error:
                logger.info(f"模拟器异常：{mock_server.error}")
        dashboard.stop()
        logger.notify = None
        tb.close()
        logger.close()

    if summary is None:
        return exit_code or 1

    summary_path = Path(cfg["paths"]["log_dir"]).parent / "runs" / f"summary_{run_id}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    control.update(summary=summary)

    if not external:
        print(f"训练结束：{summary}")
        print(f"运行摘要：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
