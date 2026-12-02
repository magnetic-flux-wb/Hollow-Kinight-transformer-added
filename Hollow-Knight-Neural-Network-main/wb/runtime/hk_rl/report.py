"""一键生成训练报告（自包含 HTML + 图表 + 分析与建议）。

数据来源：
    - control.snapshot()：本次运行的实时指标（胜/负/超时、损失、学习率……）
    - logs/train_*.jsonl：逐局明细（奖励、结局、胜率、动作分布）
    - runs/tb/<run>/：TensorBoard event 文件（损失、熵、胜率等曲线）

产出：
    wb/报告/report_<run_id>.html   —— 单文件，图表以 base64 内嵌，可直接分享/打印为 PDF
    wb/报告/latest.html            —— 最近一次报告的副本
"""
from __future__ import annotations

import base64
import html
import io
import json
import math
import statistics
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

from .episode import classify_legacy_record, wilson_ci

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ACTION_NAMES = ["Idle", "Up", "Down", "Left", "Right", "Jump", "Dash", "Attack", "Cast"]

_CJK_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
]


def _pick_font() -> str:
    available = {item.name for item in font_manager.fontManager.ttflist}
    for name in _CJK_CANDIDATES:
        if name in available:
            return name
    return "DejaVu Sans"


_FONT = _pick_font()
matplotlib.rcParams["font.sans-serif"] = [_FONT, "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

_BLUE = "#2563eb"
_ORANGE = "#f59e0b"
_GREEN = "#10b981"
_RED = "#ef4444"
_PURPLE = "#8b5cf6"
_GRID = "#e5e7eb"


# --------------------------------------------------------------------------- 数据读取
def read_metrics(path: str | Path | None) -> list[dict]:
    records: list[dict] = []
    if not path:
        return records
    file = Path(path)
    if not file.is_file():
        return records
    for line in file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _enrich_valid_records(records: list[dict]) -> list[dict]:
    """只用有效局重算滚动 100 局均值/胜率，避免旧日志里的 mean_reward 被无效局污染。"""
    rewards: deque[float] = deque(maxlen=100)
    outcomes: deque[int] = deque(maxlen=100)
    actions_window: deque[dict] = deque(maxlen=50)
    for item in records:
        rewards.append(float(item.get("reward") or 0.0))
        outcomes.append(1 if item.get("outcome") == "win" else 0)
        if isinstance(item.get("actions"), dict):
            actions_window.append(item["actions"])
        item["_mean100"] = statistics.fmean(rewards) if rewards else 0.0
        item["_win100"] = (sum(outcomes) / len(outcomes)) if outcomes else 0.0
        if actions_window:
            keys = set().union(*(a.keys() for a in actions_window))
            item["_actions50"] = {
                key: statistics.fmean(float(a.get(key, 0.0)) for a in actions_window)
                for key in keys
            }
    return records


def read_eval_results(wb_root: str | Path | None) -> list[dict]:
    """读取 runs/eval_*.json；支持单 checkpoint 和 {"results": [...]} 两种格式。"""
    results: list[dict] = []
    if not wb_root:
        return results
    for path in sorted((Path(wb_root) / "runs").glob("eval_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        items = data.get("results") if isinstance(data, dict) and "results" in data else [data]
        for item in items or []:
            if isinstance(item, dict) and "win_rate" in item:
                item.setdefault("file", path.name)
                results.append(item)
    return results[-10:]


def read_tensorboard(run_dir: str | Path | None) -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = {}
    if not run_dir:
        return series
    path = Path(run_dir)
    if not path.is_dir():
        return series
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            series[tag] = [(int(event.step), float(event.value)) for event in accumulator.Scalars(tag)]
    except Exception:
        return series
    return series


# --------------------------------------------------------------------------- 小工具
def _slope(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    y = np.asarray(values, dtype=float)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y)
    return float(np.polyfit(x, y, 1)[0])


def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _fmt(value, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _to_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _format_x(ax, xs) -> None:
    """整数刻度 + 关闭科学计数偏移（否则 episode 5769 会显示成 -1/0 + 5.77e3）。"""
    unique = sorted({int(value) for value in xs})
    if 0 < len(unique) <= 8:
        ax.set_xticks(unique)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)


# --------------------------------------------------------------------------- 图表
def chart_reward_win(records: list[dict]) -> str | None:
    if not records:
        return None
    episodes = [int(item["episode"]) for item in records]
    rewards = [float(item["reward"]) for item in records]
    means = [float(item.get("_mean100", item.get("mean_reward") or 0.0)) for item in records]
    winrates = [float(item.get("_win100", item.get("win_rate_100") or 0.0)) for item in records]

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.plot(episodes, rewards, color=_BLUE, alpha=0.35 if len(records) > 60 else 0.7,
            linewidth=0.9, marker="o" if len(records) <= 60 else None, markersize=2.5, label="单局奖励")
    ax.plot(episodes, means, color=_BLUE, linewidth=2.0, label="100 局平均奖励")
    ax.set_xlabel("Episode")
    ax.set_ylabel("奖励")
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _format_x(ax, episodes)
    for spine in ("top",):
        ax.spines[spine].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(episodes, winrates, color=_ORANGE, linewidth=1.6, linestyle="--", label="近 100 局胜率")
    ax2.set_ylabel("胜率")
    ax2.set_ylim(0, 1.02)
    ax2.spines["top"].set_visible(False)

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="center left", frameon=False, fontsize=9)
    fig.tight_layout()
    return _to_base64(fig)


def chart_loss(series: dict[str, list[tuple[int, float]]]) -> str | None:
    loss = series.get("PPO/loss") or []
    policy = series.get("PPO/policy_loss") or []
    value = series.get("PPO/value_loss") or []
    if not loss and not policy:
        return None

    fig, ax = plt.subplots(figsize=(9.2, 3.2))
    if loss:
        ax.plot([p[0] for p in loss], [p[1] for p in loss], color=_BLUE, linewidth=1.6, label="总损失")
    if policy:
        ax.plot([p[0] for p in policy], [p[1] for p in policy], color=_ORANGE, linewidth=1.2, label="策略损失")
    ax.set_xlabel("训练帧")
    ax.set_ylabel("损失")
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _format_x(ax, [p[0] for p in (loss or policy)])
    ax.spines["top"].set_visible(False)

    if value:
        ax2 = ax.twinx()
        ax2.plot([p[0] for p in value], [p[1] for p in value], color=_GREEN, linewidth=1.1, label="价值损失")
        ax2.set_ylabel("价值损失")
        ax2.spines["top"].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles + handles2, labels + labels2, loc="lower left", frameon=False, fontsize=9)
    else:
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    return _to_base64(fig)


def chart_entropy(series: dict[str, list[tuple[int, float]]]) -> str | None:
    entropy = series.get("PPO/entropy") or []
    if not entropy:
        return None
    fig, ax = plt.subplots(figsize=(9.2, 2.8))
    ax.plot([p[0] for p in entropy], [p[1] for p in entropy], color=_PURPLE, linewidth=1.5)
    ax.set_xlabel("训练帧")
    ax.set_ylabel("策略熵")
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _format_x(ax, [p[0] for p in entropy])
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    return _to_base64(fig)


def chart_actions(records: list[dict]) -> str | None:
    if not records:
        return None
    actions = records[-1].get("_actions50") or records[-1].get("actions") or {}
    if not actions:
        return None
    # Idle 是 VirtualGamePad 跳过的死位，不画进“实际按键”图
    names = [name for name in ACTION_NAMES if name in actions and name != "Idle"]
    values = [float(actions[name]) for name in names]
    order = np.argsort(values)
    names = [names[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    bars = ax.barh(names, values, color=_BLUE, alpha=0.85, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(value + 0.005, bar.get_y() + bar.get_height() / 2, f"{value:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, max(values + [0.05]) * 1.25)
    ax.set_xlabel("触发频率（最近 50 个有效局平均；已隐藏无效的 Idle 位）")
    ax.grid(True, axis="x", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _to_base64(fig)


# --------------------------------------------------------------------------- 指标与分析
def compute_stats(records: list[dict], series: dict, state: dict, invalid_records: list[dict] | None = None) -> dict:
    invalid_records = invalid_records or []
    n = len(records)
    wins = sum(1 for item in records if item.get("outcome") == "win")
    losses = sum(1 for item in records if item.get("outcome") == "loss")
    timeouts = sum(1 for item in records if item.get("outcome") == "timeout")
    win_rate = wins / n if n else None
    win_ci = wilson_ci(wins, n) if n else (0.0, 1.0)
    decisive = wins / (wins + losses) if wins + losses else None

    recent = records[-100:]
    win_rate_100 = (sum(1 for item in recent if item.get("outcome") == "win") / len(recent)) if recent else None

    rewards = [float(item.get("reward") or 0.0) for item in records]
    means = [float(item.get("_mean100", item.get("mean_reward") or 0.0)) for item in records]

    loss = series.get("PPO/loss") or []
    policy = series.get("PPO/policy_loss") or []
    value = series.get("PPO/value_loss") or []
    entropy = series.get("PPO/entropy") or []
    kl = series.get("PPO/approx_kl") or []

    frames = int(state.get("frames") or (records[-1].get("valid_frames", records[-1].get("frames", 0)) if records else 0))
    if records:
        seen_frames = int(records[-1].get("seen_frames", records[-1].get("frames", 0)) or 0)
    else:
        seen_frames = 0
    elapsed = float(state.get("elapsed") or 0.0)
    fps = seen_frames / elapsed if elapsed > 0 and seen_frames else state.get("fps")

    lengths = [float(item["episode_frames"]) for item in records if item.get("episode_frames")]
    avg_frames = statistics.fmean(lengths) if lengths else (frames / n if n and frames else None)

    last = records[-1] if records else {}
    actions = last.get("_actions50") or last.get("actions")
    invalid_action_rates = [
        float(item["invalid_action_rate"]) for item in records if item.get("invalid_action_rate") is not None
    ]
    invalid_reasons = Counter(str(item.get("invalid_reason") or "unknown") for item in invalid_records)

    entropy_max = 9.0 * math.log(2.0)
    entropy_latest = entropy[-1][1] if entropy else None

    return {
        "episodes": n,
        "raw_episodes": n + len(invalid_records),
        "invalid_episodes": len(invalid_records),
        "invalid_reasons": dict(invalid_reasons),
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "win_rate": win_rate,
        "win_rate_ci": win_ci,
        "decisive_win_rate": decisive,
        "win_rate_100": win_rate_100,
        "reward_latest": rewards[-1] if rewards else None,
        "reward_mean": statistics.fmean(rewards) if rewards else None,
        "mean_latest": means[-1] if means else None,
        "mean_best": max(means) if means else None,
        "mean_slope": _slope(means[-100:]),
        "loss_latest": loss[-1][1] if loss else None,
        "loss_recent": _mean([p[1] for p in loss[-20:]]),
        "loss_slope": _slope([p[1] for p in loss[-100:]]),
        "policy_latest": policy[-1][1] if policy else None,
        "value_latest": value[-1][1] if value else None,
        "value_recent": _mean([p[1] for p in value[-20:]]),
        "value_slope": _slope([p[1] for p in value[-100:]]),
        "kl_latest": kl[-1][1] if kl else None,
        "entropy_latest": entropy_latest,
        "entropy_max": entropy_max,
        "entropy_norm": (entropy_latest / entropy_max) if entropy_latest is not None else None,
        "entropy_slope": _slope([p[1] for p in entropy[-100:]]),
        "frames": frames,
        "seen_frames": seen_frames,
        "elapsed": elapsed,
        "fps": fps,
        "actions": actions,
        "avg_invalid_action_rate": statistics.fmean(invalid_action_rates) if invalid_action_rates else None,
        "avg_frames_per_episode": avg_frames,
        "eval_results": [],
    }


def analyze(records: list[dict], series: dict, state: dict, stats: dict) -> tuple[list[dict], list[str]]:
    findings: list[dict] = []
    suggestions: list[str] = []
    n = stats["episodes"]

    if n == 0:
        invalid = stats.get("invalid_episodes", 0)
        text = "本次运行还没有完成任何有效局，报告只含运行信息。"
        if invalid:
            text += f" 已剔除 {invalid} 局无效局（原因：{stats.get('invalid_reasons')}）。"
        return (
            [{"level": "warn" if invalid else "info", "title": "暂无有效对局", "text": text}],
            ["先完成至少 50 个有效局（建议 500 局以上）再生成报告；无效局原因见上。"],
        )

    if stats.get("invalid_episodes"):
        findings.append(
            {
                "level": "warn",
                "title": "已剔除无效局",
                "text": (
                    f"本次运行原始 {stats['raw_episodes']} 局，其中 {stats['invalid_episodes']} 局被判无效并剔除；"
                    f"原因分布：{stats.get('invalid_reasons')}。胜率/均值只统计有效局。"
                ),
            }
        )

    # ---- 胜率
    win_rate = stats["win_rate"] or 0.0
    win_rate_100 = stats["win_rate_100"] or 0.0
    ci_low, ci_high = stats.get("win_rate_ci", (0.0, 1.0))
    outcome_text = (
        f"有效局 {n} 局：胜 {stats['wins']}、负 {stats['losses']}、超时 {stats['timeouts']}；"
        f"另有 {stats['invalid_episodes']} 局无效已剔除。"
        f"总胜率 {win_rate:.1%}（95% CI {ci_low:.1%}–{ci_high:.1%}），"
        f"最近 100 局胜率 {win_rate_100:.1%}。"
    )
    if win_rate >= 0.6:
        findings.append({"level": "good", "title": "胜率良好", "text": outcome_text})
    elif win_rate >= 0.3:
        findings.append({"level": "warn", "title": "胜率中等", "text": outcome_text})
    else:
        findings.append({"level": "bad", "title": "胜率偏低", "text": outcome_text})

    if n >= 50:
        delta = win_rate_100 - win_rate
        if delta > 0.1:
            findings.append({"level": "good", "title": "近期在进步", "text": f"近 100 局胜率比总体高 {delta:.1%}，策略正在改善。"})
        elif delta < -0.1:
            findings.append({"level": "bad", "title": "近期在下滑", "text": f"近 100 局胜率比总体低 {abs(delta):.1%}，需要关注稳定性。"})

    # ---- 奖励趋势
    slope = stats["mean_slope"]
    if stats["mean_latest"] is not None:
        direction = "上升" if slope > 0 else ("下降" if slope < 0 else "基本持平")
        findings.append(
            {
                "level": "good" if slope > 0 else "warn",
                "title": "平均奖励趋势",
                "text": f"最近 100 局平均奖励斜率约为 {slope:+.3f}/局，整体{direction}；当前均值 {stats['mean_latest']:.2f}，历史最佳 {stats['mean_best']:.2f}。",
            }
        )

    # ---- 损失：分开看 critic / policy，避免“总损失平稳”掩盖 critic 不收敛
    value_recent = stats.get("value_recent")
    policy_latest = stats.get("policy_latest")
    if value_recent is not None:
        pol = f"{policy_latest:.4f}" if policy_latest is not None else "—"
        if value_recent > 10.0:
            findings.append(
                {
                    "level": "warn",
                    "title": "critic 误差偏大",
                    "text": (
                        f"value_loss 最近均值 {value_recent:.2f}，policy_loss {pol}。"
                        "总损失主要来自 critic；先做奖励归一化/独立 critic，再谈调 policy 学习率。"
                    ),
                }
            )
        elif value_recent > 1.0:
            findings.append(
                {
                    "level": "info",
                    "title": "critic 仍有改进空间",
                    "text": f"value_loss 最近均值 {value_recent:.2f}，policy_loss {pol}；可观察 explained_variance。",
                }
            )
        else:
            findings.append(
                {
                    "level": "good",
                    "title": "critic 误差已压到较小",
                    "text": f"value_loss 最近均值 {value_recent:.2f}，policy_loss {pol}。",
                }
            )

    # ---- 熵：按最大熵归一化，9 个 Bernoulli 的最大熵是 9*ln2=6.238
    entropy = stats["entropy_latest"]
    entropy_norm = stats.get("entropy_norm")
    if entropy is not None and entropy_norm is not None:
        if entropy_norm > 0.75:
            findings.append(
                {
                    "level": "warn",
                    "title": "策略仍接近均匀随机",
                    "text": (
                        f"策略熵 {entropy:.2f} / 最大熵 {stats['entropy_max']:.2f} = {entropy_norm:.0%}；"
                        "这不是“探索与利用平衡”，而是动作空间/学习信号有问题。先检查动作合法性，再考虑降熵系数。"
                    ),
                }
            )
            suggestions.append("熵长期在 75% 最大熵以上：优先重构动作空间（互斥方向/去掉 Idle 死位），而不是继续加训练量。")
        elif entropy_norm < 0.3:
            findings.append(
                {
                    "level": "warn",
                    "title": "策略接近过度确定",
                    "text": f"归一化熵 {entropy_norm:.0%}，探索不足，容易卡在局部最优。",
                }
            )
            suggestions.append("归一化熵低于 30%：适当提高熵系数或学习率，恢复探索。")
        else:
            findings.append(
                {
                    "level": "good",
                    "title": "策略开始收敛",
                    "text": f"归一化熵 {entropy_norm:.0%}，探索与利用处于可接受区间。",
                }
            )

    # ---- 动作分布（最近 50 个有效局平均）
    actions = stats["actions"] or {}
    if actions:
        attack = float(actions.get("Attack", 0.0))
        idle = float(actions.get("Idle", 0.0))
        dash = float(actions.get("Dash", 0.0))
        top = sorted(actions.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_text = "、".join(f"{name} {value:.1%}" for name, value in top)
        findings.append(
            {
                "level": "info",
                "title": "动作分布（最近 50 个有效局平均）",
                "text": (
                    f"主要动作：{top_text}；攻击 {attack:.1%}，Dash {dash:.1%}。"
                    "Idle 是 VirtualGamePad 直接跳过的无效位，不代表真实空闲；不要据此加时间惩罚。"
                ),
            }
        )
        if attack < 0.05:
            suggestions.append("攻击动作占比过低：检查动作 7 是否被正确发送，并确认攻击方向没有被 Up/Down 位干扰。")
        invalid_rate = stats.get("avg_invalid_action_rate")
        if invalid_rate is not None and invalid_rate > 0.1:
            findings.append(
                {
                    "level": "warn",
                    "title": "互斥方向同时按下",
                    "text": f"平均 {invalid_rate:.1%} 的决策同时按 Left+Right 或 Up+Down；这些控制量会互相抵消。",
                }
            )
            suggestions.append("互斥方向同按比例偏高：Phase 1 把方向改成 categorical（none/left/right + aim），或先做采样后的合法性后处理。")

    # ---- 对局长度与样本量
    if stats["avg_frames_per_episode"] is not None and stats["avg_frames_per_episode"] < 300:
        findings.append(
            {
                "level": "warn",
                "title": "对局偏短",
                "text": f"平均每局仅 {stats['avg_frames_per_episode']:.0f} 帧，可能很快死亡或频繁复位。",
            }
        )
        suggestions.append("对局过短：检查死亡复位逻辑与 max_steps，并适当降低玩家受伤惩罚的陡峭程度。")

    if n < 200:
        findings.append(
            {
                "level": "info",
                "title": "样本量偏少",
                "text": f"本次仅 {n} 局，统计结论的置信度有限。",
            }
        )
        suggestions.append(f"当前只有 {n} 局：建议至少积累 500 局（更稳妥是 1000 局以上）再评估策略。")

    if state.get("mode") == "mock" or (state.get("summary") or {}).get("mock"):
        suggestions.append("当前是模拟自检数据，结论不能直接代表真实游戏表现。")

    # ---- 通用建议
    if (stats["win_rate"] or 0) < 0.5:
        suggestions.append(
            "胜率仍低于 50%：按 Phase 0 的顺序先检查无效局/终止判定/动作合法性，再谈奖励塑形；"
            "不要先加时间惩罚或距离权重。"
        )
    if not stats.get("eval_results"):
        suggestions.append(
            "尚未运行独立评估：先执行 runtime/eval.py（20–30 个有效局），用评估胜率作为基线；"
            "训练 mean100 噪声大，不作为选模型依据。"
        )
    suggestions.append("每次只调整一类改动（终止/动作/奖励/观测），固定 20–30 局评估协议，比较评估胜率而不是训练均值。")

    # 去重保持顺序
    seen = set()
    unique: list[str] = []
    for item in suggestions:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return findings, unique


# --------------------------------------------------------------------------- HTML
_CSS = """
* { box-sizing: border-box; }
body { margin: 0; background: #f4f6fb; color: #111827;
       font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 36px 22px 70px; }
header { background: linear-gradient(135deg, #1d4ed8, #0ea5e9); color: #fff;
         border-radius: 16px; padding: 26px 28px; margin-bottom: 22px; }
header h1 { margin: 0 0 6px; font-size: 26px; letter-spacing: .5px; }
header .meta { opacity: .9; font-size: 13px; line-height: 1.7; }
h2 { font-size: 19px; margin: 30px 0 12px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(158px, 1fr)); gap: 12px; }
.card { background: #fff; border-radius: 12px; padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(16,24,40,.08); }
.card .label { font-size: 12px; color: #6b7280; margin-bottom: 6px; }
.card .value { font-size: 21px; font-weight: 650; color: #111827; }
.card .hint { font-size: 11px; color: #9ca3af; margin-top: 4px; }
.chart { background: #fff; border-radius: 12px; padding: 14px 16px 8px;
         box-shadow: 0 1px 3px rgba(16,24,40,.08); margin-bottom: 16px; }
.chart h3 { margin: 0 0 8px; font-size: 14px; color: #374151; font-weight: 600; }
.chart img { width: 100%; display: block; }
table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 12px;
        overflow: hidden; box-shadow: 0 1px 3px rgba(16,24,40,.08); font-size: 13px; }
th, td { padding: 9px 12px; text-align: right; border-bottom: 1px solid #f1f2f6; }
th { background: #f9fafb; color: #6b7280; font-weight: 600; text-align: right; }
th:first-child, td:first-child { text-align: left; }
tr:last-child td { border-bottom: none; }
.tag { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
.tag.win { background: #dcfce7; color: #15803d; }
.tag.loss { background: #fee2e2; color: #b91c1c; }
.tag.timeout { background: #fef3c7; color: #b45309; }
.finding { background: #fff; border-radius: 10px; padding: 12px 16px; margin: 8px 0;
           border-left: 4px solid #9ca3af; box-shadow: 0 1px 2px rgba(16,24,40,.06); }
.finding.good { border-left-color: #10b981; }
.finding.warn { border-left-color: #f59e0b; }
.finding.bad { border-left-color: #ef4444; }
.finding.info { border-left-color: #3b82f6; }
.finding .title { font-weight: 650; margin-bottom: 3px; }
.finding .text { color: #4b5563; font-size: 13px; line-height: 1.65; }
.suggestions { background: #fff; border-radius: 12px; padding: 18px 22px;
               box-shadow: 0 1px 3px rgba(16,24,40,.08); }
.suggestions ol { margin: 0; padding-left: 22px; }
.suggestions li { margin: 8px 0; color: #374151; font-size: 14px; line-height: 1.7; }
footer { margin-top: 32px; color: #9ca3af; font-size: 12px; text-align: center; }
@media print { body { background: #fff; } .wrap { padding: 0; }
               .card, .chart, table, .finding, .suggestions, header { box-shadow: none; }
               .chart { page-break-inside: avoid; } }
"""


def _render_html(meta: dict, stats: dict, charts: list[tuple[str, str]], records: list[dict],
                 findings: list[dict], suggestions: list[str]) -> str:
    def card(label: str, value: str, hint: str = "") -> str:
        hint_html = f'<div class="hint">{html.escape(hint)}</div>' if hint else ""
        return (
            f'<div class="card"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{value}</div>{hint_html}</div>'
        )

    ci_low, ci_high = stats.get("win_rate_ci", (0.0, 1.0))
    entropy_norm = stats.get("entropy_norm")
    eval_results = stats.get("eval_results") or []
    latest_eval = eval_results[-1] if eval_results else None
    kpis = "".join(
        [
            card(
                "本次有效局",
                f"{stats['episodes']:,}",
                f"胜 {stats['wins']} / 负 {stats['losses']} / 超时 {stats['timeouts']}",
            ),
            card(
                "无效局",
                f"{stats['invalid_episodes']:,}",
                f"已剔除；原因 {stats.get('invalid_reasons') or '无'}",
            ),
            card("总胜率", _pct(stats["win_rate"]), f"95% CI {_pct(ci_low)}–{_pct(ci_high)}"),
            card("近 100 局胜率", _pct(stats["win_rate_100"]), "仅统计有效局"),
            card("100 局平均奖励", _fmt(stats["mean_latest"]), "有效局滚动"),
            card("最佳平均奖励", _fmt(stats["mean_best"]), "训练 mean100 峰值，非评估"),
            card(
                "策略熵",
                _fmt(stats["entropy_latest"], 3),
                (
                    f"{entropy_norm:.0%} 最大熵（{stats['entropy_max']:.2f}）"
                    if entropy_norm is not None
                    else "最大熵 6.24"
                ),
            ),
            card("训练帧数", f"{stats['frames']:,}", f"读取帧 {stats['seen_frames']:,}"),
            card("平均 FPS", _fmt(stats["fps"], 1)),
            card("平均每局帧数", _fmt(stats["avg_frames_per_episode"], 0)),
            card(
                "最近独立评估",
                _pct(latest_eval.get("win_rate")) if latest_eval else "—",
                (
                    f"{latest_eval.get('valid')} 局，{Path(str(latest_eval.get('checkpoint', ''))).name}"
                    if latest_eval
                    else "未运行 eval.py"
                ),
            ),
        ]
    )

    chart_notes = {
        "损失曲线（总损失 / 策略损失 / 价值损失）": "总损失常被 critic 主导；请分开看 value_loss 与 policy_loss 的趋势，不要只看总损失。",
        "动作分布（最近 50 个有效局平均）": "Idle 是 VirtualGamePad 跳过的无效位，已隐藏；多个动作可同时触发，占比之和可能大于 100%。",
    }
    chart_html = "".join(
        f'<div class="chart"><h3>{html.escape(title)}</h3>'
        f'<img alt="{html.escape(title)}" src="data:image/png;base64,{data}">'
        + (f'<div class="hint" style="margin-top:6px">{html.escape(chart_notes[title])}</div>' if title in chart_notes else "")
        + "</div>"
        for title, data in charts
    )

    rows = []
    for item in list(reversed(records))[:20]:
        outcome = item.get("outcome", "timeout")
        tag_class = {"win": "win", "loss": "loss"}.get(outcome, "timeout")
        tag_text = {"win": "胜", "loss": "负"}.get(outcome, "超时")
        rows.append(
            "<tr>"
            f"<td>{int(item.get('episode', 0))}</td>"
            f"<td>{float(item.get('reward', 0)):.2f}</td>"
            f"<td>{float(item.get('_mean100', item.get('mean_reward') or 0.0)):.2f}</td>"
            f'<td><span class="tag {tag_class}">{tag_text}</span></td>'
            f"<td>{_pct(item.get('_win100', item.get('win_rate_100')))}</td>"
            f"<td>{float(item.get('damage_dealt') or 0.0):.0f}</td>"
            f"<td>{float(item.get('damage_taken') or 0.0):.0f}</td>"
            f"<td>{int(item.get('valid_frames', item.get('frames', 0))):,}</td>"
            "</tr>"
        )
    table = (
        "<table><thead><tr><th>Episode</th><th>奖励</th><th>100 局均值</th>"
        "<th>结果</th><th>近 100 局胜率</th><th>伤害</th><th>受击</th><th>累计有效帧</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )

    if eval_results:
        eval_rows = []
        for item in list(reversed(eval_results))[:6]:
            ci = item.get("win_rate_wilson_95") or [0.0, 1.0]
            eval_rows.append(
                "<tr>"
                f"<td>{html.escape(Path(str(item.get('checkpoint', ''))).name)}</td>"
                f"<td>{int(item.get('valid', 0))}</td>"
                f"<td>{int(item.get('wins', 0))} / {int(item.get('losses', 0))} / {int(item.get('timeouts', 0))}</td>"
                f"<td>{_pct(item.get('win_rate'))}</td>"
                f"<td>{_pct(ci[0])}–{_pct(ci[1])}</td>"
                f"<td>{_fmt(item.get('mean_game_time_s'), 1)}</td>"
                f"<td>{_fmt(item.get('mean_damage_taken'), 1)}</td>"
                f"<td>{html.escape(str(item.get('file', '')))}</td>"
                "</tr>"
            )
        eval_html = (
            "<h2>独立评估（eval.py，与训练分开）</h2><table><thead><tr>"
            "<th>Checkpoint</th><th>有效局</th><th>胜/负/超时</th><th>胜率</th>"
            "<th>95% CI</th><th>平均时长 s</th><th>平均受击</th><th>文件</th>"
            "</tr></thead><tbody>" + "".join(eval_rows) + "</tbody></table>"
        )
    else:
        eval_html = (
            '<div class="finding info"><div class="title">尚未运行独立评估</div>'
            '<div class="text">执行 runtime/eval.py（建议 20–30 个有效局）后再生成报告；'
            '训练 mean100 噪声大，不作为模型选择依据。</div></div>'
        )

    findings_html = "".join(
        f'<div class="finding {html.escape(item["level"])}">'
        f'<div class="title">{html.escape(item["title"])}</div>'
        f'<div class="text">{html.escape(item["text"])}</div></div>'
        for item in findings
    )
    suggestions_html = "".join(f"<li>{html.escape(item)}</li>" for item in suggestions)

    meta_text = " · ".join(
        [
            f"Run ID：{meta['run_id'] or '—'}",
            f"生成时间：{meta['generated_at']}",
            f"配置：{meta.get('config_path') or '—'}",
            f"动作空间：{meta.get('arch') or '—'}",
            f"模式：{meta['mode']}",
            f"设备：{meta['device']}",
            f"更新间隔：{meta['update_timestep']} 帧",
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hollow Knight PPO 训练报告 · {html.escape(meta['run_id'] or '')}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Hollow Knight PPO 训练报告</h1>
    <div class="meta">{html.escape(meta_text)}</div>
  </header>

  <h2>关键指标</h2>
  <div class="kpis">{kpis}</div>

  <h2>训练曲线</h2>
  {chart_html or '<div class="finding info"><div class="text">暂无足够数据生成图表。</div></div>'}

  {eval_html}

  <h2>最近 20 个有效局明细</h2>
  {table}

  <h2>分析与建议</h2>
  {findings_html}
  <div class="suggestions">
    <h3 style="margin-top:0">下一步建议</h3>
    <ol>{suggestions_html}</ol>
  </div>

  <footer>
    由 wb 网页控制台自动生成 · 数据来源：本次运行的 metrics.jsonl 与 TensorBoard event 文件<br>
    报告目录：{html.escape(meta['report_dir'])}
  </footer>
</div>
</body>
</html>
"""


# --------------------------------------------------------------------------- 入口
def generate(cfg: dict, state: dict, *, output_dir: str | Path | None = None) -> dict:
    """根据当前控制状态生成报告，返回 {path, name, generated_at, url}。"""
    report_dir = Path(output_dir or (Path(cfg["_wb_root"]) / cfg["report"]["output_dir"]))
    report_dir.mkdir(parents=True, exist_ok=True)

    records_all = read_metrics(state.get("metrics_path"))
    records = [item for item in records_all if classify_legacy_record(item)]
    invalid_records = [item for item in records_all if not classify_legacy_record(item)]
    records = _enrich_valid_records(records)

    series = read_tensorboard(state.get("tb_run_dir"))
    stats = compute_stats(records, series, state, invalid_records)
    stats["eval_results"] = read_eval_results(cfg.get("_wb_root"))
    findings, suggestions = analyze(records, series, state, stats)

    charts: list[tuple[str, str]] = []
    for title, builder in (
        ("奖励与胜率", lambda: chart_reward_win(records)),
        ("损失曲线（总损失 / 策略损失 / 价值损失）", lambda: chart_loss(series)),
        ("策略熵", lambda: chart_entropy(series)),
        ("动作分布（最近 50 个有效局平均）", lambda: chart_actions(records)),
    ):
        data = builder()
        if data:
            charts.append((title, data))

    meta = {
        "run_id": state.get("run_id") or datetime.now().strftime("%Y%m%d_%H%M%S"),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": state.get("mode") or "—",
        "device": state.get("device") or "—",
        "update_timestep": state.get("update_timestep") or "—",
        "report_dir": str(report_dir),
        "arch": str((cfg.get("model") or {}).get("arch", "mlp")),
        "config_path": str(cfg.get("_config_path", "")),
    }

    content = _render_html(meta, stats, charts, records, findings, suggestions)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"report_{stamp}.html"
    index = 2
    while report_path.exists():
        report_path = report_dir / f"report_{stamp}_{index}.html"
        index += 1
    report_path.write_text(content, encoding="utf-8")

    latest = report_dir / "latest.html"
    latest.write_text(content, encoding="utf-8")

    return {
        "path": str(report_path),
        "name": report_path.name,
        "latest": latest.name,
        "generated_at": meta["generated_at"],
        "url": f"/reports/{report_path.name}",
    }
