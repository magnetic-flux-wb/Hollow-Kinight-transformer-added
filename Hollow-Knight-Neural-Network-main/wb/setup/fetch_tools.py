#!/usr/bin/env python
"""下载 BepInEx 与 ViGEmBus 安装包到 wb/tools（GitHub 网络受限时可用 --only dll 跳过）。

用法：
    python setup\\fetch_tools.py
    python setup\\fetch_tools.py --only bepinex
    python setup\\fetch_tools.py --only dll
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent
TOOLS = WB / "tools"
MOD = TOOLS / "mod"

BEPINEX_URL = "https://github.com/BepInEx/BepInEx/releases/download/v5.4.23.3/BepInEx_win_x64_5.4.23.3.zip"
VIGEM_URL = "https://github.com/nefarius/ViGEmBus/releases/download/v1.22.0/ViGEmBus_1.22.0_x64_x86_arm64.exe"


def download(url: str, destination: Path) -> None:
    if destination.exists():
        print(f"✓ 已存在：{destination.name} ({destination.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"↓ {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as fp:
        shutil.copyfileobj(response, fp, length=1 << 20)
    tmp.replace(destination)
    print(f"✓ {destination.name} ({destination.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="下载训练前置依赖")
    parser.add_argument("--only", choices=["bepinex", "vigem", "dll"], help="只处理某一项")
    args = parser.parse_args()

    TOOLS.mkdir(parents=True, exist_ok=True)
    MOD.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "bepinex"):
        download(BEPINEX_URL, TOOLS / "BepInEx_win_x64_5.4.23.3.zip")
    if args.only in (None, "vigem"):
        download(VIGEM_URL, TOOLS / "ViGEmBus_1.22.0_x64_x86_arm64.exe")
    if args.only in (None, "dll"):
        project = (WB / "..").resolve()
        for name in ("DataExtractor.dll", "DataExtractor_3x_restart.dll"):
            source = project / name
            if source.is_file():
                shutil.copy2(source, MOD / name)
                print(f"✓ 已准备 mod：{name}")

    print("\n完成。下一步：")
    print("  venv\\Scripts\\python.exe setup\\install_prereqs.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
