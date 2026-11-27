"""读取 wb/config.toml，并把相对路径解析成绝对路径。"""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

WB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = WB_ROOT / "config.toml"

_REQUIRED_DIRS = {
    "checkpoint_dir": "checkpoints/weights",
    "stats_dir": "checkpoints/statistic",
    "assets_dir": "assets",
    "log_dir": "logs",
}


def load_config(path: str | os.PathLike | None = None) -> dict:
    """加载配置，返回 dict（TOML 内容 + 解析后的绝对路径）。"""
    cfg_path = Path(path or os.environ.get("HKWB_CONFIG") or DEFAULT_CONFIG)
    cfg_path = cfg_path.expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    with open(cfg_path, "rb") as fp:
        cfg = tomllib.load(fp)

    cfg["_config_path"] = str(cfg_path)
    cfg["_wb_root"] = str(WB_ROOT)

    paths = cfg.setdefault("paths", {})

    project_root = Path(paths.get("project_root", ".."))
    if not project_root.is_absolute():
        project_root = WB_ROOT / project_root
    project_root = project_root.resolve()
    if not (project_root / "Python").is_dir():
        raise FileNotFoundError(
            f"project_root 解析为 {project_root}，但其中没有 Python/ 目录。"
            "请检查 config.toml 的 [paths].project_root。"
        )
    cfg["project_root"] = str(project_root)

    for key, default in _REQUIRED_DIRS.items():
        target = Path(paths.get(key, default))
        if not target.is_absolute():
            target = WB_ROOT / target
        target.mkdir(parents=True, exist_ok=True)
        paths[key] = str(target.resolve())

    return cfg


def ensure_project(cfg: dict) -> str:
    """把原项目根目录加入 sys.path，使 `import Python.Src...` 可用。"""
    root = cfg["project_root"]
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def get(cfg: dict, section: str, key: str, default=None):
    return cfg.get(section, {}).get(key, default)
