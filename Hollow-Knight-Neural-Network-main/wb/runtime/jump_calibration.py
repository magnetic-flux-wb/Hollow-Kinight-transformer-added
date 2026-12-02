#!/usr/bin/env python
"""跳跃档位标定：测量「按住 A 的帧数 → 起跳高度」。

背景：Hollow Knight 的跳跃是可变高度的——按住 A 越久跳得越高，松开即截断。
要做「短跳/中跳/满跳」这类档位，必须先知道每一档对应多少帧。

用法（在 wb/ 下，游戏已启动、角色站在**平地**上且远离敌人）：
    venv\\Scripts\\python.exe runtime/jump_calibration.py --probe
    venv\\Scripts\\python.exe runtime/jump_calibration.py --holds 1,2,3,4,5,6,8,10,12,16 --trials 3

注意：
  - 脚本会自己接管虚拟手柄，测量期间请不要碰键鼠；
  - 需要头顶有空间（别站在低矮的通道里，否则峰值会被天花板截断）；
  - 结果写到 wb/runs/jump_calibration_*.json 与 wb/assets/jump_calibration.png；
  - 中途 Ctrl+C 会松手并保存已测到的数据。
"""
from __future__ import annotations

import argparse
import json
import sys
import statistics
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402

JUMP_BUTTON = 5  # VirtualGamePad.commands[5] = A


def read_state(pipe):
    state = pipe.read_state()
    if state is None:
        raise SystemExit("❌ 命名管道断开（游戏退出？）")
    return state


def wait_ready(pipe, gamepad, *, frames: int = 25, timeout_frames: int = 600):
    """等到「站在地上、竖直速度接近 0、位置稳定」。"""
    gamepad.update_gamepad([])
    stable = 0
    last_py = None
    for _ in range(timeout_frames):
        state = read_state(pipe)
        py = float(state.get("py") or 0.0)
        pvy = float(state.get("pvy") or 0.0)
        grounded = bool(state.get("onGround"))
        still = last_py is not None and abs(py - last_py) < 0.02
        last_py = py
        if grounded and abs(pvy) < 0.5 and still:
            stable += 1
            if stable >= frames:
                return state
        else:
            stable = 0
    raise SystemExit("❌ 等待「站稳」超时：请确认角色站在平地上、没有在移动或被打")


def measure_once(pipe, gamepad, hold: int, *, max_air: int = 400) -> dict:
    """按住 A 共 hold 帧后松开，返回峰值高度等指标。"""
    base = read_state(pipe)
    base_py = float(base.get("py") or 0.0)

    # 按住：每帧都显式下发一次，保证输入不丢
    # 峰值必须在按住期间就开始跟踪——长按档位可能在松手前就已经到达最高点
    peak = base_py
    state = base
    for _ in range(max(1, hold)):
        gamepad.update_gamepad([JUMP_BUTTON])
        state = read_state(pipe)
        peak = max(peak, float(state.get("py") or 0.0))
    release_pvy = float(state.get("pvy") or 0.0)

    # 松开
    gamepad.update_gamepad([])

    air_frames = 0
    landed = False
    for _ in range(max_air):
        state = read_state(pipe)
        air_frames += 1
        py = float(state.get("py") or 0.0)
        peak = max(peak, py)
        if state.get("onGround") and py <= base_py + 0.05:
            landed = True
            break

    return {
        "hold": hold,
        "height": round(peak - base_py, 4),
        "base_py": round(base_py, 4),
        "peak_py": round(peak, 4),
        "release_pvy": round(release_pvy, 4),
        "air_frames": air_frames,
        "landed": landed,
    }


def probe(pipe, gamepad, frames: int = 12) -> None:
    print("探测 12 帧（确认角色是否站在平地）：")
    print(f"{'py':>8} {'pvy':>8} {'onGround':>9} {'jumping':>8} {'hp':>3}")
    for _ in range(frames):
        state = read_state(pipe)
        print(
            f"{float(state.get('py') or 0):8.3f} {float(state.get('pvy') or 0):8.3f} "
            f"{str(bool(state.get('onGround'))):>9} {str(bool(state.get('jumping'))):>8} "
            f"{int(state.get('hp') or 0):3d}"
        )
    gamepad.update_gamepad([])


def plot(results: list[dict], out_png: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    holds = sorted({r["hold"] for r in results})
    means = [statistics.fmean(r["height"] for r in results if r["hold"] == h) for h in holds]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(holds, means, "o-", color="#1d4ed8")
    ax.set_xlabel("hold frames of A (1 frame = 20 ms game time)")
    ax.set_ylabel("jump height (game units)")
    ax.set_title("Hollow Knight jump height vs A-hold duration")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="跳跃档位标定")
    parser.add_argument("--config", help="配置文件路径，默认 wb/config.toml")
    parser.add_argument("--pipe-name", help="覆盖管道名")
    parser.add_argument("--holds", default="1,2,3,4,5,6,8,10,12,16", help="要测的按住帧数，逗号分隔")
    parser.add_argument("--trials", type=int, default=3, help="每个档位重复几次")
    parser.add_argument("--wait", type=float, default=60.0, help="等待管道出现的秒数")
    parser.add_argument("--probe", action="store_true", help="只打印 12 帧状态，不做测量")
    parser.add_argument("--out", help="结果 JSON 路径")
    parser.add_argument("--no-plot", action="store_true", help="不画图")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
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
                raise SystemExit(f"❌ {args.wait:.0f} 秒内没等到管道，请确认游戏已启动") from exc
            time.sleep(0.5)
    print("✅ 已连接")

    gamepad = VirtualGamePad()
    try:
        wait_ready(pipe, gamepad)
        if args.probe:
            probe(pipe, gamepad)
            return 0

        holds = [int(x) for x in args.holds.split(",") if x.strip()]
        print(f"开始标定：档位={holds}，每档 {args.trials} 次\n")
        print(f"{'hold':>5} {'height':>8} {'air':>5} {'release_pvy':>12}")
        results: list[dict] = []
        for hold in holds:
            trials = []
            for _ in range(max(1, args.trials)):
                wait_ready(pipe, gamepad)
                try:
                    row = measure_once(pipe, gamepad, hold)
                except SystemExit:
                    raise
                if row["height"] <= 0.05:
                    print(f"  ⚠️  hold={hold} 没有起跳（height={row['height']}），跳过这一次")
                    continue
                trials.append(row)
            if not trials:
                continue
            results.extend(trials)
            print(
                f"{hold:5d} {statistics.fmean(t['height'] for t in trials):8.3f} "
                f"{statistics.fmean(t['air_frames'] for t in trials):5.1f} "
                f"{statistics.fmean(t['release_pvy'] for t in trials):12.3f}"
            )
    except KeyboardInterrupt:
        print("\n⚠️ 收到 Ctrl+C，保存已测数据")
        results = []
    finally:
        try:
            gamepad.update_gamepad([])
        except Exception:
            pass
        try:
            pipe.disconnect()
        except Exception:
            pass

    if not results:
        print("没有可用数据")
        return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else Path(cfg["paths"]["assets_dir"]) / f"jump_calibration_{stamp}.json"
    payload = {
        "timestamp": stamp,
        "holds": sorted({r["hold"] for r in results}),
        "trials": args.trials,
        "samples": results,
        "mean_by_hold": {
            str(hold): round(
                statistics.fmean(r["height"] for r in results if r["hold"] == hold), 4
            )
            for hold in sorted({r["hold"] for r in results})
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out}")

    if not args.no_plot:
        png = out.with_suffix(".png")
        if plot(results, png):
            print(f"曲线已保存 {png}")

    print("\n汇总（按住帧数 -> 平均起跳高度）：")
    for hold, height in payload["mean_by_hold"].items():
        print(f"  {hold:>3} 帧 -> {height:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
