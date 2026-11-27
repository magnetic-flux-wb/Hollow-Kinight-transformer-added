#!/usr/bin/env python
"""无游戏集成测试：mock 中途切到诸神堂，验证训练守卫会松键并丢弃本局。

运行：
    venv\\Scripts\\python.exe tests\\run_mock_guard.py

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
    # 关闭控制台/TensorBoard，但保留 [train].enabled = true
    src = re.sub(r"(\[console\][^\[]*?enabled = )true", r"\1false", src, count=1)
    src = re.sub(r"(\[tensorboard\][^\[]*?enabled = )true", r"\1false", src, count=1)
    # 用独立 pipe，避免和正在运行的游戏/网页控制台抢 HK_RL_Pipe
    src = re.sub(r'(\[env\][^\[]*?pipe_name = )"[^"]*"', r'\1"HK_RL_Pipe_mock_guard"', src, count=1)
    path = tmp / "config.toml"
    path.write_text(src, encoding="utf-8")
    return path


def main() -> int:
    if not PY.is_file():
        print(f"❌ 找不到 {PY}")
        return 1

    with tempfile.TemporaryDirectory(prefix="hk_mock_guard_") as raw:
        tmp = Path(raw)
        config = make_config(tmp)
        cmd = [
            str(PY),
            str(WB / "runtime" / "train.py"),
            "--config",
            str(config),
            "--mock",
            "--max-steps",
            "320",
            "--mock-hall-after",
            "80",
            "--update-timestep",
            "128",
            "--no-tb",
            "--no-console",
            "--quiet",
            "--fresh",
            "--no-seed",
        ]
        result = subprocess.run(cmd, cwd=str(WB), text=True, capture_output=True, timeout=180)
        print(result.stdout[-2000:])
        if result.returncode != 0:
            print(result.stderr[-2000:])
            print(f"❌ 训练进程退出码 {result.returncode}")
            return 1

        logs = sorted((tmp / "logs").glob("train_*.log"))
        if not logs:
            print("❌ 没有生成训练日志")
            return 1
        text = logs[-1].read_text(encoding="utf-8", errors="replace")
        if "离开目标 BOSS 房" not in text or "已松键并丢弃本局" not in text:
            print("❌ 日志中没有出现场景守卫告警")
            print(text[-1500:])
            return 1

        summaries = sorted((tmp / "runs").glob("summary_*.json"))
        if not summaries:
            print("❌ 没有生成运行摘要")
            return 1
        summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
        if int(summary.get("dropped_episodes", 0)) < 1:
            print(f"❌ dropped_episodes={summary.get('dropped_episodes')}，守卫没有丢弃本局")
            return 1

        print(f"✅ 守卫集成测试通过：dropped_episodes={summary['dropped_episodes']}，"
              f"run_episodes={summary.get('run_episodes')}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
