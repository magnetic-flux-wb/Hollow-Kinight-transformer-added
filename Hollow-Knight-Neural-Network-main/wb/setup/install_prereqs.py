#!/usr/bin/env python
"""把 BepInEx 与 DataExtractor 数据提取 mod 安装到 Hollow Knight 游戏目录。

这是真实训练唯一的“环境外”改动，全部素材都预先放在 wb/tools 里，脚本只做解压/复制，
可以重复执行，也可用 -h 查看参数。

用法：
    venv\\Scripts\\python.exe setup\\install_prereqs.py
    venv\\Scripts\\python.exe setup\\install_prereqs.py --game "D:\\SteamLibrary\\steamapps\\common\\Hollow Knight"
    venv\\Scripts\\python.exe setup\\install_prereqs.py --install-vigem

注意：
    - 运行前请先完全退出 Hollow Knight（包括后台进程）
    - 安装 ViGEmBus 驱动需要管理员权限，会弹出 UAC
    - 如需还原：Steam 库中右键游戏 -> 属性 -> 已安装文件 -> 验证文件完整性
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WB = HERE.parent
sys.path.insert(0, str(WB / "runtime"))

from hk_rl import config as cfgmod  # noqa: E402


def is_game_running(exe: str) -> bool:
    try:
        output = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {exe}"], capture_output=True, text=True, timeout=10
        ).stdout
        return exe.lower() in output.lower()
    except Exception:
        return False


def find_tool(pattern: str) -> Path | None:
    matches = sorted((WB / "tools").glob(pattern))
    return matches[-1] if matches else None


def mod_has_restart(path: Path) -> bool:
    """训练用构建必须包含目标 boss 房自动重开逻辑。"""
    try:
        data = path.read_bytes()
    except OSError:
        return False
    return b"HealthManagerDiePatch" in data and b"WaitForSecondsRealtime" in data


def mod_candidates(cfg: dict) -> list[Path]:
    build = cfg["game"].get("plugin_build", "DataExtractor_3x_restart.dll")
    project = Path(cfg["project_root"])
    # 只安装显式配置的构建；找不到就报错，避免静默退回普通 DataExtractor.dll。
    return [WB / "tools" / "mod" / build, project / build]


def main() -> int:
    parser = argparse.ArgumentParser(description="安装 BepInEx + DataExtractor 到游戏目录")
    parser.add_argument("--game", help="游戏目录，默认读取 config.toml 的 [game].path")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 BepInEx 文件")
    parser.add_argument("--install-vigem", action="store_true", help="顺便运行 ViGEmBus 驱动安装程序")
    parser.add_argument("--dry-run", action="store_true", help="只检查素材与目标路径，不写任何文件")
    parser.add_argument("--config")
    args = parser.parse_args()

    cfg = cfgmod.load_config(args.config)
    game = Path(args.game or cfg["game"]["path"])
    exe = cfg["game"]["exe"]

    if not (game / exe).is_file():
        print(f"❌ 游戏目录无效：{game / exe} 不存在")
        print("   请用 --game 指定 Hollow Knight 目录")
        return 1

    if is_game_running(exe):
        print("❌ Hollow Knight 正在运行，请先完全退出游戏再安装 mod")
        return 1

    print(f"🎮 游戏目录：{game}")

    if args.dry_run:
        archive = find_tool("BepInEx_win_x64_*.zip")
        source = next((path for path in mod_candidates(cfg) if path.is_file()), None)
        plugin = game / cfg["game"]["plugin_dll"]
        print("🔍 dry-run：只检查，不写入任何文件")
        print(f"  BepInEx 压缩包 : {archive if archive else '缺失'}")
        print(f"  待解压到       : {game}")
        print(f"  mod DLL        : {source if source else '缺失'}")
        if source is not None:
            print(f"  含自动重开     : {'是' if mod_has_restart(source) else '否（会导致胜利后留在诸神堂）'}")
        print(f"  待复制到       : {plugin}")
        print(f"  当前 BepInEx   : {'已安装' if (game / 'BepInEx' / 'core' / 'BepInEx.dll').is_file() else '未安装'}")
        print(f"  ViGEmBus 安装包: {find_tool('ViGEmBus_*_x64_x86_arm64.exe') or '缺失'}")
        ready = archive is not None and source is not None
        print("\n素材齐全，可以执行安装。" if ready else "\n缺少素材，无法安装。")
        return 0 if ready else 1

    # 1) BepInEx
    installed = (game / "BepInEx" / "core" / "BepInEx.dll").is_file()
    if installed and not args.force:
        print("✅ BepInEx 已安装，跳过解压（如需重装请加 --force）")
    else:
        archive = find_tool("BepInEx_win_x64_*.zip")
        if archive is None:
            print("❌ wb/tools 下没有 BepInEx_win_x64_*.zip")
            print("   请先运行：python setup\\fetch_tools.py")
            return 1
        print(f"📦 解压 {archive.name} -> {game}")
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                target = (game / member).resolve()
                if not str(target).startswith(str(game.resolve())):
                    raise RuntimeError(f"压缩包内存在非法路径：{member}")
            zf.extractall(game)
        print("✅ BepInEx 安装完成")

    # 2) DataExtractor.dll（训练用构建，含自动重开）
    plugin_dir = game / "BepInEx" / "plugins"
    plugin_dir.mkdir(parents=True, exist_ok=True)

    build = cfg["game"].get("plugin_build", "DataExtractor_3x_restart.dll")
    source = next((path for path in mod_candidates(cfg) if path.is_file()), None)
    if source is None:
        print(f"❌ 找不到 {build}（wb/tools/mod 或项目根目录）")
        return 1

    destination = game / cfg["game"]["plugin_dll"]
    shutil.copy2(source, destination)
    print(f"✅ 已复制 {source.name} -> {destination.relative_to(game)}")
    if mod_has_restart(destination):
        print("   ✅ 已确认包含目标 boss 房自动重开逻辑")
    else:
        print("   ⚠️ 该 DLL 不含自动重开逻辑；训练时胜利后会留在诸神堂！")
        print(f"      请检查 [game].plugin_build（当前 {build}）或先运行 setup/build_mod.py")

    # 3) 可选：ViGEmBus 驱动
    vigem = find_tool("ViGEmBus_*_x64_x86_arm64.exe")
    if args.install_vigem:
        if vigem is None:
            print("❌ wb/tools 下没有 ViGEmBus 安装包，请先运行 setup\\fetch_tools.py")
        else:
            print(f"🚀 启动 ViGEmBus 安装程序（需要管理员权限）：{vigem}")
            subprocess.run([str(vigem)], check=False)
    elif vigem is not None:
        print("ℹ️  ViGEmBus 驱动需单独安装（管理员）：")
        print(f"     {vigem}")
        print("     或执行：winget install Nefarius.ViGEmBus")

    print()
    print("下一步：")
    print("  1. 启动游戏，确认 BepInEx 控制台出现且加载了 DataExtractor")
    print("  2. 进入 Hall of Gods -> Hornet Protector -> Attuned 难度")
    print("  3. 运行：venv\\Scripts\\python.exe runtime\\train.py")
    print()
    print("如需卸载：Steam -> 右键游戏 -> 属性 -> 已安装文件 -> 验证文件完整性")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
