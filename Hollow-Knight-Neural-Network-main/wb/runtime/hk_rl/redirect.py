"""把上游项目的落盘/绘图路径重定向到 wb/，并保持 pickle 与 checkpoint 格式完全兼容。

上游代码（Python/Src/Utils/FileUtilities.py、NeuralNetUtilities.py、StatsUtilities.py）
把文件写到当前工作目录下的 Checkpoints/ 和一条写死的 D:\\... 绝对路径。这里在不修改
原文件的前提下，替换这些静态方法：
    wb/checkpoints/weights/*.pth      模型与优化器
    wb/checkpoints/statistic/*.pkl    训练统计
    wb/assets/performance_graph.png   训练曲线
"""
from __future__ import annotations

import pickle
import shutil
from datetime import datetime
from pathlib import Path

_PROJECT_WEIGHTS = Path("Python") / "Checkpoints" / "Weights"
_PROJECT_STATS = Path("Python") / "Checkpoints" / "Statistic"


def install(cfg: dict, *, seed: bool = True, verbose: bool = True) -> None:
    """重定向落盘路径；seed=True 时把原项目的预训练权重/统计复制进 wb（仅缺失时）。"""
    import matplotlib

    matplotlib.use("Agg")

    project_root = Path(cfg["project_root"])
    weights_dir = Path(cfg["paths"]["checkpoint_dir"])
    stats_dir = Path(cfg["paths"]["stats_dir"])
    assets_dir = Path(cfg["paths"]["assets_dir"])

    if seed:
        _seed(project_root, weights_dir, stats_dir, verbose=verbose)

    from Python.Src.Utils import FileUtilities as fu
    from Python.Src.Utils import NeuralNetUtilities as nu
    from Python.Src.Utils import StatsUtilities as su

    # ---------------------------------------------------------------- stats
    def save_file(file_name: str = "stats.pkl", *data):
        path = stats_dir / Path(file_name).name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"💾 Stats saved to {path}")

    def load_file(file_name: str = "stats.pkl"):
        name = Path(file_name).name
        path = stats_dir / name
        if not path.exists():
            source = project_root / _PROJECT_STATS / name
            if source.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, path)

        try:
            with open(path, "rb") as file:
                print("💾 Stats loaded")
                data = pickle.load(file)

                if len(data) == 1 and isinstance(data[0], tuple):
                    data = data[0]
                    return data
                if len(data) == 4:
                    episodes_counter, reward_stack, episode_stats, mean_stats = data
                    best_mean_reward = -float("inf")
                elif len(data) == 5:
                    (
                        episodes_counter,
                        reward_stack,
                        episode_stats,
                        mean_stats,
                        best_mean_reward,
                    ) = data
                else:
                    raise ValueError("Invalid file format")

                return episodes_counter, reward_stack, episode_stats, mean_stats, best_mean_reward
        except FileNotFoundError:
            print(f"⚠️ File not found at {path}. Creating new empty file")
            from collections import deque

            return 0, deque(maxlen=100), [], [], -float("inf")

    # ---------------------------------------------------------------- model
    def save_model(actor_critic, optimizer, file_name: str = "HK_Model.pth"):
        import torch

        path = weights_dir / Path(file_name).name
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": actor_critic.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        torch.save(checkpoint, path)
        print(f"💾 Model saved to {path}")

    def load_model(actor_critic, optimizer, file_name: str = "HK_Model.pth") -> bool:
        import torch

        name = Path(file_name).name
        path = weights_dir / name

        if not path.exists():
            source = project_root / _PROJECT_WEIGHTS / name
            if source.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, path)

        if not path.exists():
            print(f"⚠️ {path} 不存在，网络将从随机初始化开始学习")
            return False

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        actor_critic.load_state_dict(checkpoint["model_state_dict"])
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (ValueError, KeyError) as exc:
            print(f"⚠️ 优化器状态无法恢复（{exc}），仅恢复网络权重")
        print(f"💾 Model loaded from {path}")
        return True

    # ---------------------------------------------------------------- plot
    def plot_graph(x, y, title: str = "Training Behavior"):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x, y)
        ax.set_xlabel("Episodes")
        ax.set_ylabel("Mean Reward")
        ax.set_title(title)
        ax.grid(True)
        fig.tight_layout()

        out = assets_dir / "performance_graph.png"
        fig.savefig(out, dpi=150)
        history = assets_dir / "history"
        history.mkdir(parents=True, exist_ok=True)
        fig.savefig(history / f"performance_{datetime.now():%Y%m%d_%H%M%S}.png", dpi=150)
        plt.close(fig)
        print(f"📈 Graph saved to {out}")

    fu.FileUtilities.save_file = staticmethod(save_file)
    fu.FileUtilities.load_file = staticmethod(load_file)
    su.StatsUtilities.plot_graph = staticmethod(plot_graph)
    nu.NeuralNetUtilities.save_model = staticmethod(save_model)
    nu.NeuralNetUtilities.load_model = staticmethod(load_model)


def _seed(project_root: Path, weights_dir: Path, stats_dir: Path, *, verbose: bool) -> None:
    """首次运行时把原项目的预训练权重/统计复制进 wb，避免污染原目录。"""
    copied = []
    for folder, source in ((weights_dir, project_root / _PROJECT_WEIGHTS), (stats_dir, project_root / _PROJECT_STATS)):
        if not source.is_dir():
            continue
        for file in source.iterdir():
            if not file.is_file() or file.suffix not in {".pth", ".pkl"}:
                continue
            destination = folder / file.name
            if not destination.exists():
                shutil.copy2(file, destination)
                copied.append(destination)

    if verbose and copied:
        print(f"📦 已从原项目复制 {len(copied)} 个预训练文件到 wb/checkpoints")

    # 之后所有读取都优先使用 wb 内的副本，原项目只读
