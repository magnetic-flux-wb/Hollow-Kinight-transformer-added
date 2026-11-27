"""TensorBoard 记录与本地服务管理。

- TBLogger 用 torch.utils.tensorboard.SummaryWriter 写 event 文件
- ensure_server 在需要时拉起一个独立的 tensorboard 进程，并返回访问地址
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


class TBLogger:
    def __init__(self, logdir, *, enabled: bool = True, run_name: str | None = None):
        self.enabled = bool(enabled)
        self.logdir = Path(logdir)
        self.run_dir = self.logdir / run_name if run_name else self.logdir
        self.writer = None
        if self.enabled:
            self.logdir.mkdir(parents=True, exist_ok=True)
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.run_dir))

    def scalar(self, tag: str, value, step: int) -> None:
        if self.writer is None or value is None:
            return
        try:
            self.writer.add_scalar(tag, float(value), int(step))
        except (TypeError, ValueError):
            return

    def text(self, tag: str, text: str, step: int = 0) -> None:
        if self.writer is None:
            return
        self.writer.add_text(tag, text, int(step))

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None


def ensure_server(logdir, port: int = 6006, host: str = "127.0.0.1", timeout: float = 25.0) -> str:
    """确保 TensorBoard 在指定端口运行，返回访问地址。"""
    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    url = f"http://{host}:{port}"
    if _port_open(port, host):
        return url

    cmd = [
        sys.executable,
        "-m",
        "tensorboard.main",
        "--logdir",
        str(logdir),
        "--port",
        str(port),
        "--host",
        host,
        "--reload_interval",
        "5",
        "--samples_per_plugin",
        "scalars=20000",
    ]
    log_path = logdir.parent / "tensorboard_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )

    with open(log_path, "ab") as stream:
        subprocess.Popen(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )

    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(port, host):
            return url
        time.sleep(0.4)

    raise RuntimeError(f"TensorBoard 未能在 {timeout:.0f} 秒内启动，详见 {log_path}")


def open_browser(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:
        pass
