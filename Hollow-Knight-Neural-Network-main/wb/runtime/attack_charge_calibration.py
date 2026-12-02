#!/usr/bin/env python
"""攻击蓄力标定：找出「按住攻击多少帧算蓄满」。

背景：蓄力斩需要按住攻击到蓄满再松手。公开资料给的是时间（0.75 s 带护符 / 1.35 s 不带），
要换成决策帧数，就需要知道每次决策对应多少游戏时间，以及状态里有没有可区分的信号。

用法（在 wb/ 下，角色站在平地、身边没有敌人）：
    venv\\Scripts\\python.exe runtime/attack_charge_calibration.py --probe
    venv\\Scripts\\python.exe runtime/attack_charge_calibration.py --holds 20,30,40,50,60,70,80 --trials 3

--probe 会按住攻击 90 帧再松开，逐帧打印攻击相关字段，用来看「蓄满」有没有可观测的拐点。
正式模式对每个档位重复测量，输出松手后的攻击特征（供人工判断哪一档开始变成蓄力斩）。
"""
from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402

ATTACK_BUTTON = 7  # VirtualGamePad.commands[7] = X
FIELDS = (
    "isAttacking",
    "attackDuration",
    "attackRecoveryTime",
    "attackCooldownTime",
    "attackForward",
    "attackUp",
    "attackDown",
    "dashing",
    "pvy",
)


class FrameReader:
    """后台线程持续读管道，主线程带超时取帧。

    游戏窗口失焦/暂停时 FixedUpdate 会停，管道不再来数据；没有超时的话
    read() 会永久阻塞。这里让读线程一直排队的帧进队列，主线程最多等 timeout 秒。
    """

    def __init__(self, pipe):
        self.pipe = pipe
        self.queue: queue.Queue = queue.Queue(maxsize=512)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:
            state = self.pipe.read_state()
            self.queue.put(state)
            if state is None:
                return

    def read(self, timeout: float):
        try:
            state = self.queue.get(timeout=timeout)
        except queue.Empty:
            raise SystemExit(
                f"❌ {timeout:.0f} 秒没收到游戏帧：游戏可能被暂停或窗口失焦。\n"
                "   请点一下游戏窗口保持前台，再重新运行。"
            )
        if state is None:
            raise SystemExit("❌ 命名管道断开（游戏退出？）")
        return state


def read_state(pipe, timeout: float = 10.0):
    reader = getattr(pipe, "_hk_reader", None)
    if reader is None:
        reader = FrameReader(pipe)
        pipe._hk_reader = reader
    return reader.read(timeout)


def wait_ready(pipe, gamepad, *, frames: int = 20, timeout_frames: int = 600):
    gamepad.update_gamepad([])
    stable = 0
    last_py = None
    for _ in range(timeout_frames):
        state = read_state(pipe)
        py = float(state.get("py") or 0.0)
        pvy = float(state.get("pvy") or 0.0)
        still = last_py is not None and abs(py - last_py) < 0.02
        last_py = py
        if state.get("onGround") and abs(pvy) < 0.5 and still and not state.get("isAttacking"):
            stable += 1
            if stable >= frames:
                return state
        else:
            stable = 0
    raise SystemExit("❌ 等待站稳超时：确认角色在平地、没有在攻击或受击")


def fmt_row(state) -> str:
    parts = []
    for name in FIELDS:
        value = state.get(name)
        if isinstance(value, float):
            parts.append(f"{value:7.3f}")
        elif isinstance(value, bool):
            parts.append(f"{str(value):>7}")
        else:
            parts.append(f"{str(value):>7}")
    return " ".join(parts)


def header() -> str:
    return " ".join(f"{name[:7]:>7}" for name in FIELDS)


def probe(pipe, gamepad, hold: int = 90, after: int = 15) -> None:
    print(f"按住攻击 {hold} 帧，然后松开，观察 {after} 帧\n")
    print(f"{'frame':>5} {header()}")
    for i in range(hold):
        gamepad.update_gamepad([ATTACK_BUTTON])
        state = read_state(pipe)
        print(f"{i + 1:5d} {fmt_row(state)}")
    gamepad.update_gamepad([])
    for j in range(after):
        state = read_state(pipe)
        print(f"{'r' + str(j + 1):>5} {fmt_row(state)}")


def measure_once(pipe, gamepad, hold: int, *, after: int = 12) -> dict:
    wait_ready(pipe, gamepad)
    for _ in range(max(1, hold)):
        gamepad.update_gamepad([ATTACK_BUTTON])
        read_state(pipe)
    gamepad.update_gamepad([])

    samples = []
    for _ in range(after):
        state = read_state(pipe)
        samples.append({name: state.get(name) for name in FIELDS})

    attacking_frames = sum(1 for s in samples if s.get("isAttacking"))
    max_duration = max((float(s.get("attackDuration") or 0.0) for s in samples), default=0.0)
    max_recovery = max((float(s.get("attackRecoveryTime") or 0.0) for s in samples), default=0.0)
    max_cooldown = max((float(s.get("attackCooldownTime") or 0.0) for s in samples), default=0.0)
    return {
        "hold": hold,
        "attacking_frames": attacking_frames,
        "max_attack_duration": round(max_duration, 4),
        "max_recovery": round(max_recovery, 4),
        "max_cooldown": round(max_cooldown, 4),
        "up": any(s.get("attackUp") for s in samples),
        "down": any(s.get("attackDown") for s in samples),
        "forward": any(s.get("attackForward") for s in samples),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="攻击蓄力标定")
    parser.add_argument("--config", help="配置文件路径")
    parser.add_argument("--pipe-name", help="覆盖管道名")
    parser.add_argument("--holds", default="20,30,40,50,60,70,80", help="要测的按住帧数")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--wait", type=float, default=30.0)
    parser.add_argument("--probe", action="store_true", help="逐帧打印，不做统计")
    parser.add_argument("--probe-hold", type=int, default=140, help="探针按住帧数")
    parser.add_argument("--out", help="结果 JSON 路径")
    args = parser.parse_args(argv)

    cfg = cfgmod.load_config(args.config)
    cfgmod.ensure_project(cfg)
    if args.pipe_name:
        cfg["env"]["pipe_name"] = args.pipe_name

    from Python.Src.Data import ClientPipe
    from Python.Src.Utils.VirtualGamePad import VirtualGamePad

    pipe_path = rf"\\.\pipe\{cfg['env']['pipe_name']}"
    print(f"⏳ 等待 {pipe_path} ...")
    started = time.time()
    pipe = ClientPipe.Pipe(pipe_name=cfg["env"]["pipe_name"])
    while True:
        try:
            pipe.pipe = open(pipe_path, "rb")
            break
        except OSError as exc:
            if args.wait and time.time() - started > args.wait:
                raise SystemExit("❌ 等待管道超时") from exc
            time.sleep(0.5)
    print("✅ 已连接")

    gamepad = VirtualGamePad()
    try:
        # 启动时多等一会儿：用户可能刚切回游戏，FixedUpdate 还没恢复
        read_state(pipe, timeout=300.0)
        wait_ready(pipe, gamepad)
        if args.probe:
            probe(pipe, gamepad, hold=args.probe_hold)
            return 0

        holds = [int(x) for x in args.holds.split(",") if x.strip()]
        results: list[dict] = []
        print(f"{'hold':>5} {'hit_frames':>10} {'max_dur':>8} {'max_rec':>8} {'max_cd':>7}  dir")
        for hold in holds:
            rows = [measure_once(pipe, gamepad, hold) for _ in range(max(1, args.trials))]
            results.extend(rows)
            direction = "".join(
                ["F" if any(r["forward"] for r in rows) else "-",
                 "U" if any(r["up"] for r in rows) else "-",
                 "D" if any(r["down"] for r in rows) else "-"]
            )
            print(
                f"{hold:5d} {statistics.fmean(r['attacking_frames'] for r in rows):10.1f} "
                f"{max(r['max_attack_duration'] for r in rows):8.3f} "
                f"{max(r['max_recovery'] for r in rows):8.3f} "
                f"{max(r['max_cooldown'] for r in rows):7.3f}  {direction}"
            )
    except KeyboardInterrupt:
        results = []
        print("\n⚠️ 已中断")
    finally:
        try:
            gamepad.update_gamepad([])
        except Exception:
            pass
        try:
            pipe.disconnect()
        except Exception:
            pass

    if results:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(args.out) if args.out else Path(cfg["paths"]["assets_dir"]) / f"attack_charge_{stamp}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"timestamp": stamp, "trials": args.trials, "samples": results},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
