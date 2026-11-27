"""实时训练仪表盘（rich）+ 键盘热键。

设计要点：
- 只在真正的终端（TTY）里启用；重定向/后台运行时自动退化为普通日志。
- 训练期间的日志由 RunLogger 通过 control.note() 送进"消息"区，
  不使用 rich.Live 之外的 stdout 替换，避免破坏 Live 的渲染。
- 键盘用 msvcrt 轮询；非 Windows 或非控制台时自动禁用。
"""
from __future__ import annotations

import sys
import threading
import time

try:  # rich 未安装时优雅降级
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    _RICH = True
except Exception:  # pragma: no cover
    _RICH = False

SPARK = "▁▂▃▄▅▆▇█"

HOTKEYS = (
    "[bold]p[/] 暂停/继续   [bold]s[/] 立即保存   [bold]t[/] TensorBoard   "
    "[bold]+ / -[/] 学习率   [bold]h[/] 帮助   [bold]q[/] 保存退出"
)


def _sparkline(values, width: int = 48) -> str:
    vals = [float(v) for v in list(values)[-width:]]
    if not vals:
        return "（还没有完成的 episode）"
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return SPARK[3] * len(vals)
    return "".join(
        SPARK[int((value - lo) / (hi - lo) * (len(SPARK) - 1))] for value in vals
    )


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class Dashboard:
    def __init__(self, control, *, refresh_hz: float = 4.0, enabled: bool = True, on_tensorboard=None):
        self.control = control
        self.refresh_hz = max(1.0, float(refresh_hz))
        self.enabled = bool(enabled) and _RICH and sys.stdout.isatty()
        self.on_tensorboard = on_tensorboard
        self.console = Console() if _RICH else None
        self.live = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------ 生命周期
    def start(self) -> "Dashboard":
        if not self.enabled:
            return self
        self.live = Live(self.render(), console=self.console, refresh_per_second=self.refresh_hz)
        self.live.start()

        self._threads = [
            threading.Thread(target=self._refresh_loop, name="dashboard-refresh", daemon=True),
            threading.Thread(target=self._keyboard_loop, name="dashboard-keys", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        return self

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self.live is not None:
            try:
                self.live.stop()
            except Exception:
                pass
            self.live = None

    # ------------------------------------------------------------ 循环
    def _refresh_loop(self) -> None:
        interval = 1.0 / self.refresh_hz
        while not self._stop.wait(interval):
            self._safe_update()

    def _safe_update(self) -> None:
        if self.live is None:
            return
        try:
            self.live.update(self.render())
        except Exception:
            pass

    def _keyboard_loop(self) -> None:
        try:
            import msvcrt
        except Exception:
            return

        while not self._stop.is_set():
            try:
                if not msvcrt.kbhit():
                    time.sleep(0.05)
                    continue
                key = msvcrt.getwch()
            except Exception:
                return

            if key in ("\x00", "\xe0"):  # 功能键/方向键前缀
                try:
                    msvcrt.getwch()
                except Exception:
                    pass
                continue

            try:
                self._handle_key(key.lower())
            except Exception as exc:  # 不让热键异常打断训练
                self.control.note(f"热键处理失败：{exc}")

    def _handle_key(self, key: str) -> None:
        if key == "p":
            paused = self.control.toggle_pause()
            self.control.note("⏸ 已暂停训练（继续推理，不更新权重）" if paused else "▶ 已恢复训练")
        elif key == "s":
            self.control.request_save()
        elif key == "q":
            self.control.request_stop()
            self.control.note("正在保存并退出…")
        elif key in ("+", "="):
            lr = self.control.adjust_lr(1.5)
            self.control.note(f"学习率 ×1.5 → {lr:.2e}")
        elif key in ("-", "_"):
            lr = self.control.adjust_lr(1 / 1.5)
            self.control.note(f"学习率 ÷1.5 → {lr:.2e}")
        elif key == "t":
            if self.on_tensorboard is not None:
                url = self.on_tensorboard()
                if url:
                    self.control.note(f"📊 TensorBoard：{url}")
        elif key == "h":
            self.control.note("快捷键：p 暂停/继续 | s 立即保存 | t 打开 TensorBoard | +/- 学习率 | q 保存退出")

    # ------------------------------------------------------------ 渲染
    def render(self):
        state = self.control.snapshot()
        if state["paused"]:
            status, border = "[yellow]⏸  已暂停[/]", "yellow"
        elif state["stop_requested"]:
            status, border = "[red]⏹  正在停止[/]", "red"
        else:
            status, border = "[green]▶  训练中[/]", "green"

        table = Table.grid(padding=(0, 2))
        table.add_column(justify="right", style="bold cyan", no_wrap=True)
        table.add_column(style="bold white", no_wrap=True)
        table.add_column(justify="right", style="bold cyan", no_wrap=True)
        table.add_column(style="bold white", no_wrap=True)

        table.add_row("状态", status, "设备", str(state["device"]))
        table.add_row("Episode", f"{int(state['episode']):,}", "已训练帧", f"{int(state['frames']):,}")
        table.add_row("最近奖励", _fmt(state["reward"]), "100 局均值", _fmt(state["mean_reward"]))
        table.add_row("最佳均值", _fmt(state["best_reward"]), "速度", f"{_fmt(state['fps'], 1)} fps")
        table.add_row("PPO loss", _fmt(state["loss"], 3), "策略熵", _fmt(state["entropy"], 3))
        table.add_row("学习率", f"{float(state['lr']):.2e}", "运行时长", _hms(state["elapsed"]))
        if state.get("tb_url"):
            table.add_row("TensorBoard", f"[link={state['tb_url']}]{state['tb_url']}[/]", "", "")

        messages = state["messages"][-4:]
        trend = Group(
            Text(_sparkline(state.get("rewards", [])), style="green"),
            Text(""),
            Text("\n".join(messages), style="dim"),
        )

        return Group(
            Panel(table, title="🎮 Hollow Knight PPO · 训练控制台", subtitle=HOTKEYS, border_style=border),
            Panel(trend, title="最近 40 局奖励 / 消息", border_style="grey50"),
        )
