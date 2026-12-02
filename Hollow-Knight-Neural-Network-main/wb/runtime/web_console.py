#!/usr/bin/env python
"""Hollow Knight PPO 网页控制台。

- 启动后只提供页面，**不会自动开始训练**；必须在本页勾选确认并点击「开始训练」
- 训练在后台线程中调用 runtime/train.py（注入共享 TrainerControl）
- 支持暂停/继续、立即保存、停止、动态学习率、TensorBoard
- 支持一键生成报告（wb/报告/）

用法：
    venv\\Scripts\\python.exe runtime\\web_console.py
    venv\\Scripts\\python.exe runtime\\web_console.py --port 8010 --no-browser
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hk_rl import config as cfgmod  # noqa: E402
from hk_rl import report as reportmod  # noqa: E402
from hk_rl.control import TrainerControl  # noqa: E402

WEBUI = HERE / "hk_rl" / "webui.html"
CONSOLE_APP = "hk-web-console"
CONSOLE_VERSION = "3"
STATUS_FIELDS = (
    "run_id",
    "episode",
    "frames",
    "fps",
    "reward",
    "mean_reward",
    "best_reward",
    "loss",
    "policy_loss",
    "value_loss",
    "entropy",
    "return_mean",
    "lr",
    "device",
    "win_rate",
    "win_rate_100",
    "wins",
    "losses",
    "timeouts",
    "tb_url",
    "error",
    "mode",
)


def _process_running(image: str) -> bool:
    try:
        output = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {image}"], capture_output=True, text=True, timeout=10
        ).stdout
        return image.lower() in output.lower()
    except Exception:
        return False


def _pipe_exists(name: str) -> bool:
    """枚举 \\\\.\\pipe\\ 命名空间，不建立连接，因此不会干扰正在训练时的管道。"""
    try:
        return name.lower() in {item.lower() for item in os.listdir(r"\\.\pipe")}
    except OSError:
        return False


def _steam_exe() -> Path | None:
    candidates: list[Path] = []
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            candidates.append(Path(winreg.QueryValueEx(key, "SteamPath")[0]) / "steam.exe")
    except Exception:
        pass
    candidates += [
        Path(r"C:\Program Files (x86)\Steam\steam.exe"),
        Path(r"C:\Program Files\Steam\steam.exe"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


class ConsoleState:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.control = TrainerControl(lr=float(cfg["ppo"]["lr"]))
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.report_dir = (Path(cfg["_wb_root"]) / cfg["report"]["output_dir"]).resolve()
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.game_dir = Path(cfg["game"]["path"])
        self.game_exe = cfg["game"]["exe"]
        self.pipe_name = cfg["env"]["pipe_name"]
        self.game_log = self.game_dir / "BepInEx" / "LogOutput.log"
        self.game: dict = {
            "phase": "idle",
            "message": "游戏未启动",
            "process": False,
            "plugin": False,
            "pipe": False,
            "started_at": None,
        }
        self.game_thread: threading.Thread | None = None
        self.game_lock = threading.Lock()
        self.game_log_offset = 0

    # ------------------------------------------------------------ 训练
    def phase(self) -> str:
        thread = self.thread
        if thread is None:
            return "idle"
        if thread.is_alive():
            return "paused" if self.control.paused else "running"
        if self.control.state.get("status") == "出错":
            return "error"
        return "finished"

    def resolve_max_episodes(self, opts: dict) -> int:
        """网页里填 0 / 留空时按配置的默认局数（默认 300）执行。"""
        value = int(opts.get("max_episodes") or 0)
        if value <= 0:
            value = int(self.cfg["train"].get("default_episodes", 300))
        return max(1, value)

    def build_argv(self, opts: dict) -> list[str]:
        argv = ["--no-console"]
        # 把自己启动时用的配置透传给 train.py；否则 train.main() 会退回默认
        # wb/config.toml，导致「用 --config 启动控制台却跑了另一套配置」。
        config_path = self.cfg.get("_config_path")
        if config_path:
            argv += ["--config", str(config_path)]
        if opts.get("mode") == "mock":
            argv.append("--mock")
        max_frames = int(opts.get("max_frames") or 0)
        if max_frames > 0:
            argv += ["--max-frames", str(max_frames)]
        argv += ["--max-episodes", str(self.resolve_max_episodes(opts))]
        if opts.get("device"):
            argv += ["--device", str(opts["device"])]
        if opts.get("update_timestep"):
            argv += ["--update-timestep", str(int(opts["update_timestep"]))]
        return argv

    def start(self, opts: dict) -> tuple[bool, str]:
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return False, "已有训练在运行，请先停止"
            argv = self.build_argv(opts)
            self.control.reset_for_run()
            self.control.update(
                mode=opts.get("mode", "real"),
                status="启动训练…",
                started_at=time.time(),
                max_episodes=self.resolve_max_episodes(opts),
            )
            self.thread = threading.Thread(target=self._run, args=(argv,), name="training", daemon=True)
            self.thread.start()
            print(f"[web] 训练线程已启动（{' '.join(argv)}）")
            return True, ""

    def _run(self, argv: list[str]) -> None:
        try:
            import train

            code = train.main(argv, control=self.control)
            self.control.update(exit_code=code)
        except SystemExit as exc:
            self.control.update(status="出错", error=f"SystemExit: {exc}")
        except Exception:
            detail = traceback.format_exc()
            print(detail)
            self.control.update(status="出错", error=detail.strip().splitlines()[-1])
        finally:
            self.control.update(finished_at=time.time())
            print(f"[web] 训练线程结束，状态={self.control.state.get('status')}")

    # ------------------------------------------------------------ 状态
    def status_payload(self) -> dict:
        snap = self.control.snapshot()
        payload = {"phase": self.phase(), "now": time.time(), "report_dir": str(self.report_dir)}
        payload["app"] = CONSOLE_APP
        payload["arch"] = str((self.cfg.get("model") or {}).get("arch", "mlp"))
        payload["config_path"] = str(self.cfg.get("_config_path", ""))
        payload["version"] = CONSOLE_VERSION
        for field in STATUS_FIELDS:
            payload[field] = snap.get(field)
        payload["paused"] = snap.get("paused", False)
        payload["stop_requested"] = snap.get("stop_requested", False)
        payload["elapsed"] = snap.get("elapsed", 0)
        for field in ("reward_series", "winrate_series", "loss_series", "entropy_series", "messages"):
            payload[field] = snap.get(field) or []
        payload["max_episodes"] = snap.get("max_episodes", 0)
        payload["default_episodes"] = int(self.cfg["train"].get("default_episodes", 300))
        payload["run_episodes"] = (
            (snap.get("wins") or 0) + (snap.get("losses") or 0) + (snap.get("timeouts") or 0)
        )
        payload["game"] = self.game_status()
        return payload

    # ------------------------------------------------------------ 启动游戏
    def _log_size(self) -> int:
        try:
            return self.game_log.stat().st_size
        except OSError:
            return 0

    def _log_text(self) -> str:
        try:
            with open(self.game_log, "rb") as fp:
                fp.seek(self.game_log_offset)
                return fp.read().decode("utf-8", errors="ignore")
        except OSError:
            return ""

    def _plugin_loaded(self) -> bool:
        text = self._log_text().lower()
        return "loading [hollow knight data extractor" in text or "data extractor 1.0.0" in text

    def _plugin_loaded_any(self) -> bool:
        try:
            text = self.game_log.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
        return "loading [hollow knight data extractor" in text or "data extractor 1.0.0" in text

    def game_status(self) -> dict:
        process = _process_running(self.game_exe)
        status = dict(self.game)
        status["process"] = process
        status["pipe"] = _pipe_exists(self.pipe_name) if process else False
        if process and not status.get("plugin"):
            status["plugin"] = self._plugin_loaded_any()
        if process and status.get("plugin"):
            # 自愈：即使上次启动超时，只要游戏和 mod 已就绪就恢复为 ready
            status["phase"] = "ready"
            suffix = " · 数据管道已就绪" if status["pipe"] else ""
            status["message"] = f"游戏已运行 · DataExtractor 已加载{suffix}；进入 Hornet Protector 后开始训练"
            self.game.update(
                phase="ready", plugin=True, pipe=status["pipe"], message=status["message"]
            )
        elif process and status["phase"] == "idle":
            status["message"] = "游戏已在运行；进入 Hall of Gods 的 Hornet Protector 后开始训练"
        if not process and status["phase"] == "ready":
            status["phase"] = "idle"
            status["message"] = "游戏未启动"
            self.game.update(phase="idle", plugin=False, pipe=False, message="游戏未启动")
        if status["phase"] in ("launching", "loading_mod"):
            status["elapsed"] = round(time.time() - (status.get("started_at") or time.time()), 1)
        return status

    def start_game(self) -> tuple[bool, str]:
        if _process_running(self.game_exe):
            self.game.update(phase="ready", process=True, message="游戏已在运行；进入 Hornet Protector 后开始训练")
            return True, "游戏已在运行"
        with self.game_lock:
            if self.game_thread is not None and self.game_thread.is_alive():
                return False, "正在启动中，请稍候"
            self.game_log_offset = self._log_size()
            self.game.update(
                phase="launching",
                message="正在通过 Steam 启动游戏…",
                process=False,
                plugin=False,
                pipe=False,
                started_at=time.time(),
            )
            self.game_thread = threading.Thread(target=self._launch_game, name="game-launch", daemon=True)
            self.game_thread.start()
        return True, ""

    def _launch_game(self) -> None:
        exe_path = self.game_dir / self.game_exe
        try:
            if not exe_path.is_file():
                raise RuntimeError(f"找不到游戏：{exe_path}")
            steam = _steam_exe()
            if steam is None:
                raise RuntimeError("未找到 steam.exe，请手动启动游戏")
            appid = int(self.cfg["game"].get("steam_appid", 367520))
            if not _process_running("steam.exe"):
                subprocess.Popen([str(steam), "-silent"])
                time.sleep(5)
            subprocess.Popen([str(steam), "-applaunch", str(appid)])
            print(f"[web] 已请求 Steam 启动 AppID {appid}")
            deadline = time.time() + 90
            started = False
            while time.time() < deadline:
                if _process_running(self.game_exe):
                    started = True
                    break
                time.sleep(1)
            if not started:
                # 备用通道：Steam 客户端卡住时，用 steam:// 协议再试一次
                print("[web] -applaunch 未生效，改用 steam:// 协议重试")
                try:
                    os.startfile(f"steam://rungameid/{appid}")
                except OSError as exc:
                    print(f"[web] steam:// 启动失败：{exc}")
                deadline = time.time() + 120
                while time.time() < deadline:
                    if _process_running(self.game_exe):
                        started = True
                        break
                    time.sleep(1)
            if not started:
                raise RuntimeError("未检测到游戏进程（已尝试 -applaunch 与 steam:// 两种方式）")
            self.game.update(phase="loading_mod", process=True, message="游戏已启动，等待 BepInEx 加载 DataExtractor…")
            deadline = time.time() + 180
            while time.time() < deadline:
                if self._plugin_loaded():
                    break
                if not _process_running(self.game_exe):
                    raise RuntimeError("游戏进程已退出，请查看 BepInEx 日志")
                time.sleep(1)
            else:
                raise RuntimeError("180 秒内未从 BepInEx 日志检测到 DataExtractor 加载，请检查 mod 安装")
            self.game.update(
                phase="ready",
                plugin=True,
                pipe=_pipe_exists(self.pipe_name),
                message="DataExtractor 已加载；进入 Hall of Gods 的 Hornet Protector 后可开始训练",
            )
            print("[web] DataExtractor 已加载")
        except Exception as exc:
            self.game.update(phase="error", message=str(exc), plugin=False)
            print(f"[web] 启动游戏失败：{exc}")

    # ------------------------------------------------------------ 报告
    def generate_report(self) -> dict:
        return reportmod.generate(self.cfg, self.control.snapshot())

    def list_reports(self) -> list[dict]:
        items = []
        for path in sorted(self.report_dir.glob("report_*.html"), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
            stat = path.stat()
            items.append(
                {
                    "name": path.name,
                    "url": f"/reports/{quote(path.name)}",
                    "size": stat.st_size,
                    "time": datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M"),
                }
            )
        return items

    def resolve_report(self, name: str) -> Path | None:
        candidate = (self.report_dir / Path(unquote(name)).name).resolve()
        if candidate.parent != self.report_dir:
            return None
        if not candidate.is_file() or candidate.suffix.lower() not in {".html", ".png", ".md"}:
            return None
        return candidate


class Handler(BaseHTTPRequestHandler):
    server_version = "HKWebConsole/1.0"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------ 基础
    def _state(self) -> ConsoleState:
        return self.server.state  # type: ignore[attr-defined]

    def _json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 1_000_000:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def _send_json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # 降低噪音：状态轮询不打印
        message = fmt % args
        if "/api/status" in message:
            return
        print(f"[web] {message}")

    # ------------------------------------------------------------ GET
    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        state = self._state()
        try:
            if path in ("/", "/index.html"):
                self._send_bytes(WEBUI.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send_json(state.status_payload())
            elif path == "/api/game/status":
                self._send_json({"ok": True, "game": state.game_status()})
            elif path == "/api/reports":
                self._send_json({"ok": True, "reports": state.list_reports()})
            elif path.startswith("/reports/"):
                file = state.resolve_report(path[len("/reports/"):])
                if file is None:
                    self._send_json({"ok": False, "error": "报告不存在"}, 404)
                else:
                    ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                    self._send_bytes(file.read_bytes(), ctype)
            else:
                self._send_json({"ok": False, "error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------ POST
    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        state = self._state()
        payload = self._json_body()
        try:
            if path == "/api/start":
                if not payload.get("confirm"):
                    self._send_json({"ok": False, "error": "必须在控制台勾选确认后才能开始训练"}, 400)
                    return
                mode = payload.get("mode", "real")
                if mode not in {"real", "mock"}:
                    self._send_json({"ok": False, "error": "未知模式"}, 400)
                    return
                if state.phase() in {"running", "paused"}:
                    self._send_json({"ok": False, "error": "已有训练在运行"}, 409)
                    return
                ok, error = state.start(payload)
                self._send_json({"ok": ok, "error": error}, 200 if ok else 409)
            elif path == "/api/pause":
                paused = state.control.toggle_pause()
                self._send_json({"ok": True, "paused": paused})
            elif path == "/api/save":
                state.control.request_save()
                self._send_json({"ok": True})
            elif path == "/api/stop":
                state.control.request_stop()
                self._send_json({"ok": True})
            elif path == "/api/lr":
                try:
                    if "value" in payload:
                        lr = state.control.set_lr(float(payload["value"]))
                    else:
                        lr = state.control.adjust_lr(float(payload.get("factor", 1.0)))
                except (TypeError, ValueError):
                    self._send_json({"ok": False, "error": "学习率参数无效"}, 400)
                    return
                self._send_json({"ok": True, "lr": lr})
            elif path == "/api/report":
                try:
                    result = state.generate_report()
                    self._send_json({"ok": True, **result})
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"生成报告失败：{exc}"}, 500)
            elif path == "/api/game/start":
                ok, message = state.start_game()
                self._send_json({"ok": ok, "message": message}, 200 if ok else 409)
            elif path == "/api/tensorboard":
                from hk_rl.tb import ensure_server

                tb_dir = (Path(state.cfg["_wb_root"]) / state.cfg["tensorboard"]["logdir"]).resolve()
                try:
                    url = ensure_server(tb_dir, int(state.cfg["tensorboard"]["port"]))
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                    return
                self._send_json({"ok": True, "url": url})
            else:
                self._send_json({"ok": False, "error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass


class ConsoleServer(ThreadingHTTPServer):
    """单实例 HTTP 服务：禁止端口复用，避免同一端口起多个控制台。"""

    allow_reuse_address = False
    allow_reuse_port = False
    daemon_threads = True


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def find_running_console(host: str, start: int, tries: int = 20) -> str | None:
    """在端口范围内查找已经运行的控制台，返回它的 URL。"""
    for port in range(start, start + tries):
        if not _port_in_use(host, port):
            continue
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=1.5) as response:
                data = json.loads(response.read())
        except Exception:
            continue
        if data.get("app") == CONSOLE_APP:
            return f"http://{host}:{port}/"
    return None


def pick_port(host: str, port: int, tries: int = 20) -> int:
    for candidate in range(port, port + tries):
        if _port_in_use(host, candidate):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
            except OSError:
                continue
        return candidate
    raise RuntimeError(f"{host}:{port} 起的 {tries} 个端口都被占用")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Hollow Knight PPO 网页控制台")
    parser.add_argument("--config", help="配置文件路径，默认 wb/config.toml")
    parser.add_argument("--host", default=None, help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=None, help="监听端口，默认 8000")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args(argv)

    cfg = cfgmod.load_config(args.config)
    web_cfg = cfg.get("web", {})
    host = args.host or web_cfg.get("host", "127.0.0.1")
    base_port = int(args.port or web_cfg.get("port", 8000))

    existing = find_running_console(host, base_port)
    if existing:
        print("=" * 64)
        print("  检测到控制台已经在运行，不会重复启动")
        print(f"  地址：{existing}")
        print("  已为你打开浏览器；如需重启，请先关闭原来的控制台窗口。")
        print("=" * 64)
        if web_cfg.get("open_browser", True) and not args.no_browser:
            webbrowser.open(existing)
        return 0

    port = pick_port(host, base_port)
    state = ConsoleState(cfg)
    server = ConsoleServer((host, port), Handler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]

    url = f"http://{host}:{port}/"
    print("=" * 64)
    print("  Hollow Knight PPO 网页控制台")
    print(f"  地址：{url}")
    print("  训练不会自动开始，请在网页中确认后开始")
    print("  Ctrl+C 停止服务（会先请求保存训练）")
    print("=" * 64)

    if web_cfg.get("open_browser", True) and not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n[web] 收到 Ctrl+C，正在停止训练线程…")
        state.control.request_stop()
        if state.thread is not None:
            state.thread.join(timeout=20)
    finally:
        server.server_close()
    print("[web] 已退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
