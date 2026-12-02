#!/usr/bin/env python
"""训练环境自检：一次性检查 Python、依赖、CUDA、项目文件、游戏、BepInEx、ViGEmBus。

用法：
    venv\\Scripts\\python.exe runtime\\check.py
    venv\\Scripts\\python.exe runtime\\check.py --game "D:\\...\\Hollow Knight"

退出码 0 = 没有致命问题；1 = 存在 FAIL。结果同时写入 wb/logs/check_report.json。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402

RESULTS: list[tuple[str, str, str, list[str]]] = []
OK, WARN, FAIL = "PASS", "WARN", "FAIL"
_ICON = {OK: "✅", WARN: "⚠️ ", FAIL: "❌"}


def add(level: str, name: str, detail: str, fixes: list[str] | None = None) -> None:
    RESULTS.append((level, name, detail, fixes or []))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mod_has_restart(path: Path) -> bool:
    """训练用构建必须包含目标 boss 房自动重开逻辑。"""
    try:
        data = path.read_bytes()
    except OSError:
        return False
    return b"HealthManagerDiePatch" in data and b"WaitForSecondsRealtime" in data


def check_python() -> None:
    add(OK, "Python", f"{sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 10):
        add(FAIL, "Python 版本", "需要 3.10+（本项目使用 match 语法）", ["安装 Python 3.10+ 后重建 venv"])


def check_packages() -> None:
    for module, attr in (
        ("numpy", "__version__"),
        ("torch", "__version__"),
        ("matplotlib", "__version__"),
        ("rich", "__version__"),
        ("tensorboard", "__version__"),
    ):
        try:
            imported = __import__(module)
            try:
                from importlib.metadata import version as pkg_version

                version = pkg_version(module)
            except Exception:
                version = getattr(imported, attr, "?")
            add(OK, f"依赖 {module}", version)
        except Exception as exc:
            add(FAIL, f"依赖 {module}", f"导入失败：{exc}", [f"venv\\Scripts\\python.exe -m pip install {module}"])

    try:
        from torch.utils.tensorboard import SummaryWriter  # noqa: F401

        add(OK, "TensorBoard 写入器", "torch.utils.tensorboard 可用")
    except Exception as exc:
        add(FAIL, "TensorBoard 写入器", f"不可用：{exc}", ["重新运行 setup_env.ps1"])

    try:
        import vgamepad  # noqa: F401

        from importlib.metadata import version

        add(OK, "依赖 vgamepad", version("vgamepad"))
    except Exception as exc:
        add(FAIL, "依赖 vgamepad", f"导入失败：{exc}", ["运行 setup_env.ps1 重新安装依赖"])

    try:
        import torch

        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability(0)
            add(
                OK,
                "CUDA",
                f"{torch.version.cuda} | {torch.cuda.get_device_name(0)} | sm_{capability[0]}{capability[1]}",
            )
        else:
            add(WARN, "CUDA", "torch 已装但 CUDA 不可用，训练将使用 CPU", ["该网络很小，CPU 也能训练；如需 GPU 请检查驱动"])
    except Exception as exc:
        add(WARN, "CUDA", f"无法检测：{exc}", [])


def check_project(cfg: dict) -> int | None:
    project = Path(cfg["project_root"])
    required = [
        "Python/main.py",
        "Python/Src/Data/ClientPipe.py",
        "Python/Src/Data/DataHandler.py",
        "Python/Src/Models/ActorCritic.py",
        "Python/Src/Models/NeuralNetTraining.py",
        "Python/Src/Utils/NeuralNetUtilities.py",
    ]
    missing = [name for name in required if not (project / name).is_file()]
    if missing:
        add(FAIL, "项目文件", f"缺少：{', '.join(missing)}", ["检查 config.toml 的 [paths].project_root"])
    else:
        add(OK, "项目文件", f"{project}")

    try:
        from Python.Src.Data.DataHandler import DataHandler

        amount = int(cfg["env"]["boss_state_amount"])
        sample = {
            "px": 20.0, "py": 30.0, "pvx": 0.0, "pvy": 0.0,
            "hp": 5, "maxHp": 5, "soul": 0, "maxSoul": 99,
            "facingRight": True, "onGround": True, "jumping": False,
            "dashing": False, "invulnerable": False, "isAttacking": False,
            "bx": 25.0, "by": 30.0, "bvx": 0.0, "bvy": 0.0,
            "bossHp": 800, "bossMaxHp": 800, "bossState": 0,
            "bossStateAmount": amount, "bossScene": int(cfg["env"]["boss_scene_hash"]),
        }
        from hk_rl.obs import build_obs_spec

        legacy = int(DataHandler.treat_data(sample).size)
        if legacy != 15 + amount:
            add(
                WARN,
                "上游特征维度",
                f"DataHandler 输出 {legacy} 维，期望 {15 + amount} 维",
                ["检查 Python/Src/Data/DataHandler.py 的 treat_data 是否被改动"],
            )
        spec = build_obs_spec(cfg)
        arch = str((cfg.get("model") or {}).get("arch", "mlp")).lower()
        extra_obs = 4 if arch == "macro" else 0
        input_dim = spec.flat_dim + extra_obs
        add(OK, "观测规格", spec.describe())
        add(
            OK,
            "特征维度",
            f"bossStateAmount={amount} -> 每帧 {spec.frame_dim} 维 "
            f"x 窗口 {spec.window} -> 输入 {input_dim} 维",
        )

        weights = sorted(Path(cfg["paths"]["checkpoint_dir"]).glob("*.pth"))
        if not weights:
            add(WARN, "权重", "wb/checkpoints/weights 下没有 .pth，将从随机初始化开始", [])
        else:
            import torch

            checkpoint = torch.load(weights[0], map_location="cpu", weights_only=False)
            expected = checkpoint["model_state_dict"]["shared.0.weight"].shape[1]
            if expected == input_dim:
                add(OK, "权重兼容性", f"{weights[0].name} 输入 {expected} 维，与当前配置一致")
            else:
                add(
                    FAIL,
                    "权重兼容性",
                    f"{weights[0].name} 需要 {expected} 维，当前配置产生 {input_dim} 维",
                    [
                        "修改 config.toml 的 [env].boss_state_amount（每帧特征 = 15 + 该值）、"
                        "[model].window，或 [obs].use_cooldowns / [obs].derived_timers",
                        "或用 python runtime/train.py --fresh 从头训练",
                    ],
                )
        return input_dim
    except Exception as exc:
        add(WARN, "特征维度", f"无法计算：{exc}", [])

    stats = Path(cfg["paths"]["stats_dir"]) / "stats.pkl"
    if stats.is_file():
        try:
            import pickle

            with open(stats, "rb") as fp:
                data = pickle.load(fp)
            add(OK, "训练统计", f"{stats.name} 可读（{len(data)} 个字段）")
        except Exception as exc:
            add(WARN, "训练统计", f"{stats.name} 无法读取：{exc}", ["删除该文件后重新训练"])
    else:
        add(WARN, "训练统计", "尚无 stats.pkl，首次训练会新建", [])


def find_game(cfg: dict, override: str | None) -> Path | None:
    game = Path(override or cfg["game"]["path"])
    if not (game / cfg["game"]["exe"]).is_file():
        add(
            FAIL,
            "游戏目录",
            f"未找到 {game / cfg['game']['exe']}",
            ["修改 config.toml 的 [game].path，或运行 check.py --game <路径>"],
        )
        return None
    add(OK, "游戏目录", str(game))
    return game


def check_bepinex(game: Path, cfg: dict) -> None:
    core = [game / "winhttp.dll", game / "doorstop_config.ini", game / "BepInEx" / "core" / "BepInEx.dll"]
    missing = [str(path.relative_to(game)) for path in core if not path.is_file()]
    if missing:
        add(
            FAIL,
            "BepInEx",
            f"未安装（缺少 {', '.join(missing)}）",
            ["运行 venv\\Scripts\\python.exe setup\\install_prereqs.py 安装 wb/tools 中的 BepInEx"],
        )
    else:
        add(OK, "BepInEx", "已安装（BepInEx 5.4.x）")

    plugin = game / cfg["game"]["plugin_dll"]
    if not plugin.is_file():
        add(
            FAIL,
            "数据提取 mod",
            f"未找到 {plugin.relative_to(game)}",
            ["运行 setup/install_prereqs.py 安装训练用 mod（3x + 自动重开）"],
        )
        return

    add(OK, "数据提取 mod", str(plugin.relative_to(game)))
    build = cfg["game"].get("plugin_build", "DataExtractor_3x_restart.dll")
    if not mod_has_restart(plugin):
        add(
            FAIL,
            "mod 训练构建",
            "已安装的 DLL 不含自动重开逻辑（普通 DataExtractor.dll）；胜利后会留在诸神堂并可能进错 boss 房",
            [
                f"运行 setup/install_prereqs.py 安装 {build}",
                "或 venv\\Scripts\\python.exe setup\\install_prereqs.py --force",
                "或 venv\\Scripts\\python.exe setup\\build_mod.py --install",
            ],
        )
    else:
        add(OK, "mod 训练构建", "含目标 boss 房自动重开（3x + restart）")

    source = Path(cfg["project_root"]) / build
    if source.is_file():
        same = sha256(source) == sha256(plugin)
        add(
            OK if same else WARN,
            "mod 版本",
            f"与仓库 {build} 一致" if same else f"与仓库 {build} 不同（可能已更新，请重新安装）",
        )
    else:
        add(WARN, "mod 版本", f"仓库根目录没有 {build} 可供比对", [])


def check_vigem() -> None:
    try:
        output = subprocess.run(
            ["sc", "query", "ViGEmBus"], capture_output=True, text=True, timeout=10
        ).stdout
        if "RUNNING" in output or "STOPPED" in output:
            add(OK, "ViGEmBus 驱动", "已安装")
        else:
            raise RuntimeError("服务不存在")
    except Exception:
        driver = Path(r"C:\Windows\System32\drivers\ViGEmBus.sys")
        if driver.is_file():
            add(WARN, "ViGEmBus 驱动", "驱动文件存在但服务未注册", ["以管理员身份重新安装 ViGEmBus"])
        else:
            add(
                FAIL,
                "ViGEmBus 驱动",
                "未安装：vgamepad 无法向游戏发送手柄输入",
                [
                    "以管理员身份运行 wb/tools/ViGEmBus_1.22.0_x64_x86_arm64.exe 并重启",
                    "或执行 winget install Nefarius.ViGEmBus",
                ],
            )


def check_process(game_exe: str) -> None:
    try:
        output = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {game_exe}"], capture_output=True, text=True, timeout=10
        ).stdout
        if game_exe.lower() in output.lower():
            add(OK, "游戏进程", "正在运行")
        else:
            add(WARN, "游戏进程", "未运行（开始真实训练前请启动游戏并进入 Hornet Protector 场景）", [])
    except Exception as exc:
        add(WARN, "游戏进程", f"无法检测：{exc}", [])


def check_web(cfg: dict) -> None:
    wb = Path(cfg["_wb_root"])
    missing = [
        rel
        for rel in ("runtime/web_console.py", "runtime/hk_rl/webui.html", "runtime/hk_rl/report.py")
        if not (wb / rel).is_file()
    ]
    if missing:
        add(FAIL, "网页控制台", f"缺少：{', '.join(missing)}", ["重新运行 setup_env.ps1 或检查 wb/runtime"])
    else:
        add(OK, "网页控制台", "web_console.py / webui.html / report.py 均在")

    report_dir = wb / cfg.get("report", {}).get("output_dir", "报告")
    report_dir.mkdir(parents=True, exist_ok=True)
    add(OK, "报告目录", str(report_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description="Hollow Knight 训练环境自检")
    parser.add_argument("--config")
    parser.add_argument("--game")
    args = parser.parse_args()

    try:
        cfg = cfgmod.load_config(args.config)
        cfgmod.ensure_project(cfg)
    except Exception as exc:
        print(f"❌ 配置加载失败：{exc}")
        return 1

    check_python()
    check_packages()
    check_project(cfg)
    check_web(cfg)

    game = find_game(cfg, args.game)
    if game is not None:
        check_bepinex(game, cfg)
        check_process(cfg["game"]["exe"])
    check_vigem()

    fails = sum(1 for level, *_ in RESULTS if level == FAIL)
    warns = sum(1 for level, *_ in RESULTS if level == WARN)

    print()
    for level, name, detail, fixes in RESULTS:
        print(f"{_ICON[level]} {name:<14} {detail}")
        for fix in fixes:
            print(f"        → {fix}")

    print()
    print(f"结果：{len(RESULTS) - fails - warns} 项通过，{warns} 项警告，{fails} 项失败")

    report = {
        "summary": {"pass": len(RESULTS) - fails - warns, "warn": warns, "fail": fails},
        "checks": [
            {"level": level, "name": name, "detail": detail, "fixes": fixes}
            for level, name, detail, fixes in RESULTS
        ],
    }
    report_path = Path(cfg["paths"]["log_dir"]) / "check_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告：{report_path}")

    if fails:
        print("\n训练 prerequisites 尚未全部满足；先按上面的 → 提示处理。")
    else:
        print("\n环境已就绪，可以运行：console.bat（网页控制台）")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
