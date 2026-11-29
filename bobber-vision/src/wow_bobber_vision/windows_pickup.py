from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from threading import Event, Thread

from .windows import GameWindow, WindowsCapture


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra_info", wintypes.WPARAM),
    ]


class Input(ctypes.Structure):
    # MOUSEINPUT is the largest member of Win32's INPUT union.
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


class PickupBlocked(RuntimeError):
    pass


class WindowsPickup:
    """One verified right-click on the foreground game's confirmed point."""

    def __init__(self, desktop: WindowsCapture) -> None:
        self.desktop = desktop
        self.api = desktop.api
        self.stopped = Event()
        self._close = Event()
        self._ready = Event()
        self._hotkey_error: OSError | None = None
        self._thread = Thread(target=self._listen_for_stop, name="pickup-emergency-stop", daemon=True)
        api = self.api
        api.GetAsyncKeyState.argtypes = [ctypes.c_int]
        api.GetAsyncKeyState.restype = ctypes.c_short
        api.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        api.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        api.WindowFromPoint.argtypes = [wintypes.POINT]
        api.WindowFromPoint.restype = wintypes.HWND
        api.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        api.GetAncestor.restype = wintypes.HWND
        api.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        api.SendInput.restype = wintypes.UINT

    def __enter__(self) -> WindowsPickup:
        self._thread.start()
        if not self._ready.wait(2) or self._hotkey_error is not None:
            self.__exit__(None, None, None)
            raise RuntimeError("无法注册急停 Ctrl+Alt+J，请关闭占用该热键的程序") from self._hotkey_error
        return self

    def __exit__(self, *exception: object) -> None:
        self._close.set()
        self._thread.join()

    def _listen_for_stop(self) -> None:
        if not self.api.RegisterHotKey(None, 1, 0x4003, ord("J")):
            self._hotkey_error = ctypes.WinError(ctypes.get_last_error())
            self._ready.set()
            return
        self._ready.set()
        message = wintypes.MSG()
        try:
            while not self._close.wait(0.01):
                if self.api.PeekMessageW(ctypes.byref(message), None, 0x0312, 0x0312, 1):
                    self.stopped.set()
                    break
        finally:
            self.api.UnregisterHotKey(None, 1)

    def click(
        self, window: GameWindow, point: tuple[int, int], deadline_ns: int,
    ) -> tuple[int, int]:
        left, top, right, bottom = window.bounds
        x, y = left + point[0], top + point[1]
        if not (left <= x < right and top <= y < bottom):
            raise PickupBlocked("确认点超出游戏客户区")
        target = wintypes.POINT(x, y)
        self._check_target(window, target, deadline_ns)
        if not self.api.SetCursorPos(x, y):
            raise ctypes.WinError(ctypes.get_last_error())
        # Let the game observe the cursor move before the click.
        self.stopped.wait(0.035)
        actual = wintypes.POINT()
        if not self.api.GetCursorPos(ctypes.byref(actual)) or (actual.x, actual.y) != (x, y):
            raise PickupBlocked("鼠标未到达确认点")
        self._check_target(window, actual, deadline_ns)
        events = (Input * 2)(Input(mouse=MouseInput(flags=0x0008)), Input(mouse=MouseInput(flags=0x0010)))
        ctypes.set_last_error(0)
        sent = self.api.SendInput(len(events), events, ctypes.sizeof(Input))
        if sent != len(events):
            error = ctypes.get_last_error()
            if sent == 1:
                self.api.SendInput(1, ctypes.byref(events[1]), ctypes.sizeof(Input))
            raise RuntimeError(f"Windows 接收了 {sent}/2 个鼠标事件，错误码 {error}")
        return x, y

    def _check_target(self, window: GameWindow, point: wintypes.POINT, deadline_ns: int) -> None:
        if self.stopped.is_set() or all(self._pressed(key) for key in (0x11, 0x12, ord("J"))):
            raise PickupBlocked("已按下急停")
        if time.monotonic_ns() >= deadline_ns:
            raise PickupBlocked("拾取时机已过期")
        if self.desktop.foreground_window() != window:
            raise PickupBlocked("游戏窗口失焦或客户区已变化")
        hit = self.api.WindowFromPoint(point)
        if not hit or self.api.GetAncestor(hit, 2) != window.handle:  # GA_ROOT
            raise PickupBlocked("确认点被其他窗口遮挡")
        if any(self._pressed(key) for key in (0x01, 0x02, 0x04, 0x10, 0x11, 0x12)):
            raise PickupBlocked("用户正按住鼠标键或修饰键")

    def _pressed(self, key: int) -> bool:
        return self.api.GetAsyncKeyState(key) < 0
