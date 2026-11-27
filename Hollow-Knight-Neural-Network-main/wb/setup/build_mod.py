#!/usr/bin/env python
"""编译 C# DataExtractor mod（3 倍速 + 目标 boss 房自动重开）。

用法：
    venv\\Scripts\\python.exe setup\\build_mod.py
    venv\\Scripts\\python.exe setup\\build_mod.py --install
    venv\\Scripts\\python.exe setup\\build_mod.py --game "D:\\SteamLibrary\\steamapps\\common\\Hollow Knight"

默认输出 wb/tools/mod/DataExtractor_3x_restart.dll；--install 会同时复制到
游戏目录的 BepInEx/plugins/DataExtractor.dll（安装前请退出游戏）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent
PROJECT = WB.parent
sys.path.insert(0, str(WB / "runtime"))

from hk_rl import config as cfgmod  # noqa: E402

SOURCE_DIR = PROJECT / "C#" / "DataExtractor" / "DataExtractor"
SOURCES = [SOURCE_DIR / "DataExtractorMod.cs", SOURCE_DIR / "GameStates.cs"]
DEFAULT_OUT = WB / "tools" / "mod" / "DataExtractor_3x_restart.dll"


def find_csc() -> Path | None:
    env = os.environ.get("CSC")
    if env and Path(env).is_file():
        return Path(env)
    candidates = [
        Path(r"C:\BuildTools\MSBuild\Current\Bin\Roslyn\csc.exe"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\Roslyn\csc.exe"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\Roslyn\csc.exe"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\MSBuild\Current\Bin\Roslyn\csc.exe"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\MSBuild\Current\Bin\Roslyn\csc.exe"),
        Path(r"C:\Program Files\dotnet\sdk") / "csc.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    found = shutil.which("csc")
    return Path(found) if found else None


def find_managed(game: Path) -> Path | None:
    candidates = [
        game / "hollow_knight_Data" / "Managed",
        game / "Hollow Knight_Data" / "Managed",
        SOURCE_DIR / "bin" / "Debug",
    ]
    for path in candidates:
        if (path / "Assembly-CSharp.dll").is_file():
            return path
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_refs(managed: Path, core: Path) -> list[Path]:
    framework = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319")
    if not (framework / "mscorlib.dll").is_file():
        framework = Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319")
    refs = [framework / "mscorlib.dll", framework / "System.dll", framework / "System.Core.dll"]
    refs += [
        managed / "netstandard.dll",
        core / "0Harmony.dll",
        core / "BepInEx.dll",
        managed / "Assembly-CSharp.dll",
        managed / "Assembly-CSharp-firstpass.dll",
        managed / "PlayMaker.dll",
        managed / "UnityEngine.dll",
        managed / "UnityEngine.CoreModule.dll",
        managed / "UnityEngine.Physics2DModule.dll",
        managed / "TeamCherry.Localization.dll",
    ]
    missing = [str(path) for path in refs if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少引用：" + ", ".join(missing))
    return refs


def main() -> int:
    parser = argparse.ArgumentParser(description="编译 DataExtractor 训练用 mod")
    parser.add_argument("--game", help="游戏目录，默认读取 config.toml 的 [game].path")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"输出 DLL（默认 {DEFAULT_OUT}）")
    parser.add_argument("--install", action="store_true", help="同时复制到游戏 BepInEx/plugins")
    parser.add_argument("--config")
    args = parser.parse_args()

    cfg = cfgmod.load_config(args.config)
    game = Path(args.game or cfg["game"]["path"])
    managed = find_managed(game)
    if managed is None:
        print(f"❌ 找不到游戏托管 DLL 目录：{game}")
        print("   请确认 [game].path，或用 --game 指定 Hollow Knight 目录")
        return 1

    csc = find_csc()
    if csc is None:
        print("❌ 找不到 Roslyn csc.exe")
        print("   安装 Visual Studio Build Tools（含 .NET 桌面生成工具），或设置环境变量 CSC")
        return 1

    core = game / "BepInEx" / "core"
    if not (core / "BepInEx.dll").is_file():
        print(f"❌ 找不到 BepInEx：{core}")
        return 1

    missing = [str(path) for path in SOURCES if not path.is_file()]
    if missing:
        print("❌ 缺少源文件：" + ", ".join(missing))
        return 1

    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(csc),
        "/nologo",
        "/target:library",
        "/langversion:latest",
        f"/out:{out}",
        *[f"/r:{path}" for path in build_refs(managed, core)],
        *[str(path) for path in SOURCES],
    ]
    print(f"🔨 {csc}")
    print(f"   {managed}")
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode != 0:
        print("❌ 编译失败：")
        print(result.stdout)
        print(result.stderr)
        return 1

    data = out.read_bytes()
    for marker in (b"HealthManagerDiePatch", b"WaitForSecondsRealtime", b"TargetScene"):
        if marker not in data:
            print(f"❌ 编译产物缺少标记 {marker!r}，可能不是训练用构建")
            return 1

    print(f"✅ 已生成 {out}")
    print(f"   sha256={sha256(out)}  size={out.stat().st_size}")

    # 默认输出在 wb/tools/mod 时，同步一份到仓库根目录，供 check.py 比对。
    repo_copy = PROJECT / out.name
    if out.parent == (WB / "tools" / "mod").resolve() and repo_copy.resolve() != out.resolve():
        shutil.copy2(out, repo_copy)
        print(f"✅ 已同步到 {repo_copy}")

    if args.install:
        plugin = game / cfg["game"]["plugin_dll"]
        plugin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, plugin)
        print(f"✅ 已安装到 {plugin}")
        print(f"   sha256={sha256(plugin)}")
    else:
        print("   加 --install 可复制到游戏 BepInEx/plugins/DataExtractor.dll（请先退出游戏）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
