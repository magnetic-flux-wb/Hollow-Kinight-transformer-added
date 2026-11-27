"""用 Windows 命名管道模拟 C# DataExtractor 的数据流。

这样在没有启动游戏、没有装 BepInEx/ViGEmBus 的机器上也能把训练链路跑通：
    HornetSim.step()  ->  105 字节二进制  ->  Python/ClientPipe 解析  ->  PPO

字节格式与 DataExtractorMod.cs 里 BinaryWriter 的写入顺序逐字段对应。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
import threading

FORMAT = "<ffffiiii???????f?f????fff?????ffffiiiii"
PAYLOAD_SIZE = struct.calcsize(FORMAT)
assert PAYLOAD_SIZE == 105, f"payload 应为 105 字节，实际 {PAYLOAD_SIZE}"

PIPE_ACCESS_OUTBOUND = 0x00000002
PIPE_TYPE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
ERROR_PIPE_CONNECTED = 535

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateNamedPipeW.restype = wt.HANDLE
_kernel32.CreateNamedPipeW.argtypes = [
    wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPVOID,
]
_kernel32.ConnectNamedPipe.restype = wt.BOOL
_kernel32.ConnectNamedPipe.argtypes = [wt.HANDLE, wt.LPVOID]
_kernel32.DisconnectNamedPipe.argtypes = [wt.HANDLE]
_kernel32.CloseHandle.argtypes = [wt.HANDLE]
_kernel32.WriteFile.restype = wt.BOOL
_kernel32.WriteFile.argtypes = [
    wt.HANDLE, ctypes.c_char_p, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPVOID,
]

INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def pack_state(state: dict) -> bytes:
    """把 state 字典打包成 105 字节，字段顺序与 DataExtractorMod.cs 一致。"""
    return struct.pack(
        FORMAT,
        float(state["px"]), float(state["py"]), float(state["pvx"]), float(state["pvy"]),
        int(state["hp"]), int(state["maxHp"]), int(state["soul"]), int(state["maxSoul"]),
        bool(state["facingRight"]), bool(state["onGround"]), False, False,
        bool(state["jumping"]), False, bool(state["dashing"]), 0.0,
        False, 0.0,
        True, False, bool(state["invulnerable"]),
        bool(state["isAttacking"]), 0.0, 0.0, 0.0,
        False, False, False, True, False,
        float(state["bx"]), float(state["by"]), float(state["bvx"]), float(state["bvy"]),
        int(state["bossHp"]), int(state["bossMaxHp"]), int(state["bossState"]),
        int(state["bossStateAmount"]), int(state["bossScene"]),
    )


class MockPipeServer(threading.Thread):
    """在后台线程里扮演游戏端的管道服务端。"""

    def __init__(self, pipe_name: str, env, hz: float = 240.0, on_frame=None):
        super().__init__(daemon=True, name="MockPipeServer")
        self.path = rf"\\.\pipe\{pipe_name}"
        self.env = env
        self.period = 0.0 if hz <= 0 else 1.0 / float(hz)
        self.on_frame = on_frame
        self.frames = 0
        self.error: Exception | None = None
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        handle = _kernel32.CreateNamedPipeW(
            self.path,
            PIPE_ACCESS_OUTBOUND,
            PIPE_TYPE_BYTE | PIPE_WAIT,
            1,
            1 << 16,
            1 << 16,
            0,
            None,
        )
        if handle == INVALID_HANDLE_VALUE or handle is None:
            self.error = OSError(ctypes.get_last_error(), f"CreateNamedPipeW 失败: {self.path}")
            return

        try:
            if not _kernel32.ConnectNamedPipe(handle, None):
                error = ctypes.get_last_error()
                if error != ERROR_PIPE_CONNECTED:
                    self.error = OSError(error, "ConnectNamedPipe 失败")
                    return

            while not self._stop_event.is_set():
                state = self.env.step()
                payload = pack_state(state)
                written = wt.DWORD(0)
                if not _kernel32.WriteFile(handle, payload, len(payload), ctypes.byref(written), None):
                    break  # 客户端关闭管道
                self.frames += 1
                if self.on_frame is not None:
                    self.on_frame(self.frames, state)
                if self.period:
                    self._stop_event.wait(self.period)
        except Exception as exc:  # pragma: no cover - 防御性
            self.error = exc
        finally:
            _kernel32.DisconnectNamedPipe(handle)
            _kernel32.CloseHandle(handle)
