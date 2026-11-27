#!/usr/bin/env python
"""Phase 0 无游戏集成测试：mock 正常训练，检查有效局/无效局统计。

运行：
    venv\\Scripts\\python.exe tests\\run_mock_episode.py

退出码 0 = 通过；1 = 失败。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WB = Path(__file__).resolve().parents[1]
PY = WB / "venv" / "Scripts" / "python.exe"


def make_config(tmp: Path) -> Path:
    src = (WB / "config.toml").read_text(encoding="utf-8")
    root = tmp.as_posix()
    for key, sub in (
        ("checkpoint_dir", "weights"),
        ("stats_dir", "statistic"),
        ("assets_dir", "assets"),
        ("log_dir", "logs"),
    ):
        src = re.sub(rf'{key} = "[^"]*"', f'{key} = "{root}/{sub}"', src, count=1)
    # 关闭控制台/TensorBoard
    src = re.sub(r"(\[console\][^\[]*?enabled = )true", r"\1false", src, count=1)
    src = re.sub(r"(\[tensorboard\][^\[]*?enabled = )true", r"\1false", src, count=1)
    # 独立 pipe，避免和正在运行的游戏/网页控制台抢 HK_RL_Pipe
    src = re.sub(r'(\[env\][^\[]*?pipe_name = )"[^"]*"', r'\1"HK_RL_Pipe_mock_episode"', src, count=1)
    # mock 不 sleep，测试更快
    src = re.sub(r"(\[mock\][^\[]*?hz = )[0-9.]+", r"\g<1>0.0", src, count=1)
    path = tmp / "config.toml"
    path.write_text(src, encoding="utf-8")
    return path


def main() -> int:
    if not PY.is_file():
        print(f"❌ 找不到 {PY}")
        return 1

    with tempfile.TemporaryDirectory(prefix="hk_mock_episode_") as raw:
        tmp = Path(raw)
        config = make_config(tmp)
        cmd = [
            str(PY),
            str(WB / "runtime" / "train.py"),
            "--config",
            str(config),
            "--mock",
            "--max-episodes",
            "3",
            "--max-frames",
            "8000",
            "--update-timestep",
            "128",
            "--no-tb",
            "--no-console",
            "--quiet",
            "--fresh",
            "--no-seed",
        ]
        result = subprocess.run(cmd, cwd=str(WB), text=True, capture_output=True, timeout=240)
        print(result.stdout[-3000:])
        if result.returncode != 0:
            print(result.stderr[-3000:])
            print(f"❌ 训练进程退出码 {result.returncode}")
            return 1

        summaries = sorted((tmp / "runs").glob("summary_*.json"))
        if not summaries:
            print("❌ 没有生成运行摘要")
            return 1
        summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
        if int(summary.get("run_episodes", -1)) != 3:
            print(f"❌ run_episodes={summary.get('run_episodes')}，期望 3")
            return 1
        if int(summary.get("valid_episodes", -1)) != 3:
            print(f"❌ valid_episodes={summary.get('valid_episodes')}，期望 3")
            return 1
        if "invalid_episodes" not in summary:
            print("❌ summary 缺少 invalid_episodes")
            return 1
        if int(summary.get("valid_frames", 0)) <= 0:
            print(f"❌ valid_frames={summary.get('valid_frames')}")
            return 1

        metrics = sorted((tmp / "logs").glob("train_*.jsonl"))
        if not metrics:
            print("❌ 没有生成 metrics.jsonl")
            return 1
        rows = [json.loads(line) for line in metrics[-1].read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            print("❌ metrics.jsonl 为空")
            return 1
        required = {"valid", "invalid_reason", "battle_id", "damage_dealt", "damage_taken", "heals", "steps"}
        missing = required - set(rows[-1])
        if missing:
            print(f"❌ metrics 缺少字段：{sorted(missing)}")
            return 1
        valid_rows = [r for r in rows if r.get("valid")]
        if not valid_rows:
            print("❌ metrics 中没有有效局")
            return 1

        print(f"✅ 有效局集成测试通过：valid_episodes={summary['valid_episodes']}，"
              f"invalid_episodes={summary['invalid_episodes']}，valid_frames={summary['valid_frames']}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
