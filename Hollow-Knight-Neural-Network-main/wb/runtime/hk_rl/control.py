"""训练控制台的共享状态：暂停 / 立即保存 / 停止 / 动态学习率 / 指标序列。

网页控制台（HTTP 线程）与训练主循环（另一个线程）通过这个对象交互，
内部用锁保证线程安全；所有需要展示的指标都放在 snapshot() 里。
"""
from __future__ import annotations

import threading
import time
from collections import deque


class TrainerControl:
    def __init__(self, lr: float, *, min_lr: float = 1e-5, max_lr: float = 1e-2):
        self._lock = threading.Lock()
        self.lr = float(lr)
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr)
        self.paused = False
        self.stop_requested = False
        self._save_requested = False
        self._pending_lr: float | None = None
        self.started_at = time.time()

        self.state: dict = {
            "status": "空闲",
            "mode": "",
            "run_id": "",
            "episode": 0,
            "frames": 0,
            "fps": 0.0,
            "reward": None,
            "mean_reward": None,
            "best_reward": None,
            "loss": None,
            "policy_loss": None,
            "value_loss": None,
            "entropy": None,
            "return_mean": None,
            "lr": self.lr,
            "device": "-",
            "update_timestep": 0,
            "max_episodes": 0,
            "tb_url": "",
            "tb_run_dir": "",
            "metrics_path": "",
            "log_path": "",
            "wins": 0,
            "losses": 0,
            "timeouts": 0,
            "win_rate": None,
            "win_rate_100": None,
            "actions": {},
            "summary": None,
            "exit_code": None,
            "error": None,
            "started_at": None,
            "finished_at": None,
            "rewards": [],
        }
        self.reward_series: deque[list] = deque(maxlen=300)
        self.winrate_series: deque[list] = deque(maxlen=300)
        self.loss_series: deque[list] = deque(maxlen=300)
        self.entropy_series: deque[list] = deque(maxlen=300)
        self.messages: deque[str] = deque(maxlen=8)

    # ------------------------------------------------------------ 状态写入
    def update(self, **kwargs) -> None:
        with self._lock:
            self.state.update(kwargs)
            self.state["lr"] = self.lr

    def note(self, message: str) -> None:
        message = " ".join(str(message).split())
        if not message:
            return
        with self._lock:
            self.messages.append(message)

    def snapshot(self) -> dict:
        with self._lock:
            data = dict(self.state)
            data["paused"] = self.paused
            data["stop_requested"] = self.stop_requested
            data["lr"] = self.lr
            data["elapsed"] = time.time() - self.started_at
            data["messages"] = list(self.messages)
            data["reward_series"] = [list(item) for item in self.reward_series]
            data["winrate_series"] = [list(item) for item in self.winrate_series]
            data["loss_series"] = [list(item) for item in self.loss_series]
            data["entropy_series"] = [list(item) for item in self.entropy_series]
            return data

    # ------------------------------------------------------------ 序列
    def push_reward(self, episode: int, reward: float) -> None:
        with self._lock:
            self.reward_series.append([int(episode), float(reward)])

    def push_winrate(self, episode: int, rate: float) -> None:
        with self._lock:
            self.winrate_series.append([int(episode), float(rate)])

    def push_loss(self, step: int, loss: float) -> None:
        with self._lock:
            self.loss_series.append([int(step), float(loss)])

    def push_entropy(self, step: int, entropy: float) -> None:
        with self._lock:
            self.entropy_series.append([int(step), float(entropy)])

    # ------------------------------------------------------------ 运行生命周期
    def reset_for_run(self) -> None:
        """每次新训练开始时清空上次运行的数据（保留 lr / tb_url）。"""
        with self._lock:
            self.paused = False
            self.stop_requested = False
            self._save_requested = False
            self._pending_lr = None
            self.reward_series.clear()
            self.winrate_series.clear()
            self.loss_series.clear()
            self.entropy_series.clear()
            self.messages.clear()
            self.state.update(
                status="准备中",
                episode=0,
                frames=0,
                fps=0.0,
                reward=None,
                mean_reward=None,
                best_reward=None,
                loss=None,
                policy_loss=None,
                value_loss=None,
                entropy=None,
                return_mean=None,
                wins=0,
                losses=0,
                timeouts=0,
                win_rate=None,
                win_rate_100=None,
                actions={},
                summary=None,
                exit_code=None,
                error=None,
                rewards=[],
                started_at=time.time(),
                finished_at=None,
            )

    # ------------------------------------------------------------ 控制指令
    def toggle_pause(self) -> bool:
        with self._lock:
            self.paused = not self.paused
            return self.paused

    def request_save(self) -> None:
        with self._lock:
            self._save_requested = True

    def consume_save(self) -> bool:
        with self._lock:
            requested, self._save_requested = self._save_requested, False
            return requested

    def request_stop(self) -> None:
        with self._lock:
            self.stop_requested = True

    def consume_stop(self) -> bool:
        with self._lock:
            return self.stop_requested

    def adjust_lr(self, factor: float) -> float:
        with self._lock:
            self.lr = min(self.max_lr, max(self.min_lr, self.lr * factor))
            self._pending_lr = self.lr
            return self.lr

    def set_lr(self, value: float) -> float:
        with self._lock:
            self.lr = min(self.max_lr, max(self.min_lr, float(value)))
            self._pending_lr = self.lr
            return self.lr

    def consume_lr(self) -> float | None:
        with self._lock:
            pending, self._pending_lr = self._pending_lr, None
            return pending
