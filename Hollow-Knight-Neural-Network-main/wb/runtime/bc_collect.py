#!/usr/bin/env python
"""行为克隆数据采集：让旧 MLP 策略（采样模式）打若干分钟，记录 (观测窗口, 动作)。

要点：
  - **必须用采样模式**。旧策略的确定性 argmax 是所有位同时按下（0% 胜率），
    只有采样行为才有 70% 的水平。
  - 记录观测窗口（368 维）和 9 个伯努利位的概率，供 bc_train.py 映射成 7 个动作头。

用法（wb 下，游戏在 Boss 房）：
    venv\\Scripts\\python.exe runtime/bc_collect.py --frames 30000
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402


class Reader:
    def __init__(self, pipe):
        self.pipe = pipe
        self.q: queue.Queue = queue.Queue(maxsize=1024)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            st = self.pipe.read_state()
            self.q.put(st)
            if st is None:
                return

    def read(self, timeout=120.0):
        try:
            st = self.q.get(timeout=timeout)
        except queue.Empty:
            raise SystemExit("❌ 没有收到游戏帧：游戏可能暂停或失焦")
        if st is None:
            raise SystemExit("❌ 管道断开")
        return st


def main(argv=None) -> int:
    cfg = cfgmod.load_config()
    cfgmod.ensure_project(cfg)

    import torch

    from Python.Src.Data import ClientPipe
    from Python.Src.Models.ActorCritic import ActorCritic
    from Python.Src.Utils.VirtualGamePad import VirtualGamePad
    from hk_rl.scene_guard import is_target_state
    from hk_rl.obs import WindowBuilder, build_obs_spec

    parser = argparse.ArgumentParser(description="行为克隆数据采集")
    parser.add_argument("--frames", type=int, default=30000)
    parser.add_argument("--checkpoint", default=None, help="教师权重，默认 wb/checkpoints/weights/HK_Model.pth")
    parser.add_argument("--out", default=None)
    parser.add_argument("--wait", type=float, default=300.0)
    args = parser.parse_args(argv)

    obs_spec = build_obs_spec(cfg)
    teacher_path = Path(args.checkpoint or (Path(cfg["_wb_root"]) / "checkpoints" / "weights" / "HK_Model.pth"))
    checkpoint = torch.load(str(teacher_path), map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    input_dim = int(state["shared.0.weight"].shape[1])
    teacher = ActorCritic(input_dim, 9)
    teacher.load_state_dict(state)
    teacher.eval()
    print(f"教师已加载：{teacher_path}  输入 {input_dim} 维")

    pipe_path = rf"\\.\pipe\{cfg['env']['pipe_name']}"
    print(f"⏳ 等待 {pipe_path} ...")
    pipe = ClientPipe.Pipe(pipe_name=cfg["env"]["pipe_name"])
    started = time.time()
    while True:
        try:
            pipe.pipe = open(pipe_path, "rb")
            break
        except OSError as exc:
            if args.wait and time.time() - started > args.wait:
                raise SystemExit("❌ 等待管道超时") from exc
            time.sleep(0.5)
    print("✅ 已连接，教师开始打")

    reader = Reader(pipe)
    pad = VirtualGamePad()
    windows = WindowBuilder(obs_spec)
    boss_hash = int(cfg["env"]["boss_scene_hash"])
    boss_amount = int(cfg["env"]["boss_state_amount"])

    obs_list: list[np.ndarray] = []
    prob_list: list[np.ndarray] = []
    frames = 0
    skipped = 0

    try:
        reader.read(300.0)
        while frames < args.frames:
            st = reader.read()
            if not is_target_state(st, boss_hash, boss_amount):
                pad.update_gamepad([])
                windows.reset()
                skipped += 1
                continue

            if float(st.get("hp") or 0) <= 0:
                pad.update_gamepad([])
                windows.reset()

            win = windows.push(st, prev_action=None)
            x = torch.as_tensor(win.flat, device="cpu").unsqueeze(0)
            with torch.no_grad():
                probs = teacher.actor(teacher.shared(x)).squeeze(0).numpy()
            bits = (np.random.random(probs.shape) < probs).astype(np.uint8)

            obs_list.append(win.flat.astype(np.float32))
            prob_list.append(probs.astype(np.float32))
            frames += 1

            active = [i for i, flag in enumerate(bits) if flag == 1]
            pad.update_gamepad(active)

            if frames % 5000 == 0:
                print(f"  已采集 {frames}/{args.frames} 帧（跳过非战斗帧 {skipped}）")
    except KeyboardInterrupt:
        print("\n⚠️ 已中断，保存已采集数据")
    finally:
        pad.update_gamepad([])
        try:
            pipe.disconnect()
        except Exception:
            pass

    if not obs_list:
        print("没有采集到数据")
        return 1

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else (Path(cfg["_wb_root"]) / "runs" / f"bc_data_{stamp}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=np.stack(obs_list), probs=np.stack(prob_list))
    print(f"\n已保存 {len(obs_list)} 帧 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
