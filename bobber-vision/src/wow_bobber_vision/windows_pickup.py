from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from threading import Event, Thread

from .windows import GameWindow, WindowsCapture


VK_MBUTTON = 0x04
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra_info", wintypes.WPARAM),
    ]


class KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("key", wintypes.WORD), ("scan_code", wintypes.WORD), ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD), ("extra_info", wintypes.WPARAM),
    ]


class InputData(ctypes.Union):
    _fields_ = [("mouse", MouseInput), ("keyboard", KeyboardInput)]


class Input(ctypes.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("type", wintypes.DWORD), ("data", InputData)]


def cast_key(value: str) -> int:
    key = value.upper()
    if key == "MIDDLE":
        return VK_MBUTTON
    if len(key) == 1 and key in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        return ord(key)
    function_keys = {f"F{number}": 0x6F + number for number in range(1, 13)}
    if key in function_keys:
        return function_keys[key]
    raise ValueError("--cast-key 支持单个英文字母、数字、F1 至 F12 或 middle（鼠标中键）")


class PickupBlocked(RuntimeError):
    pass


class WindowsPickup:
    """Verified keyboard and mouse events directed at the foreground game."""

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
        api.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        api.MapVirtualKeyW.restype = wintypes.UINT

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
        self._send(Input(mouse=MouseInput(flags=0x0008)), Input(mouse=MouseInput(flags=0x0010)))
        return x, y

    def park_cursor(self, window: GameWindow) -> tuple[int, int]:
        _, _, right, bottom = window.bounds
        x, y = right - 1, bottom - 1
        deadline_ns = time.monotonic_ns() + 500_000_000
        self._check_target(window, wintypes.POINT(x, y), deadline_ns)
        if not self.api.SetCursorPos(x, y):
            raise ctypes.WinError(ctypes.get_last_error())
        actual = wintypes.POINT()
        if not self.api.GetCursorPos(ctypes.byref(actual)) or (actual.x, actual.y) != (x, y):
            raise PickupBlocked("鼠标未到达游戏画面右下角")
        return x, y

    def cast(self, window: GameWindow, key: int) -> None:
        deadline_ns = time.monotonic_ns() + 2_000_000_000
        # Ctrl+Alt+B must be released before sending the game's own binding.
        while True:
            self._check_window(window, deadline_ns)
            if not any(self._pressed(button) for button in (0x11, 0x12, 0x10, ord("B"), key)):
                break
            self.stopped.wait(0.02)
        if key == VK_MBUTTON:
            cursor = wintypes.POINT()
            left, top, right, bottom = window.bounds
            if not self.api.GetCursorPos(ctypes.byref(cursor)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not (left <= cursor.x < right and top <= cursor.y < bottom):
                raise PickupBlocked("请将鼠标移到游戏画面内")
            self._check_target(window, cursor, deadline_ns)
            self._send(
                Input(mouse=MouseInput(flags=MOUSEEVENTF_MIDDLEDOWN)),
                Input(mouse=MouseInput(flags=MOUSEEVENTF_MIDDLEUP)),
            )
            return
        scan_code = self.api.MapVirtualKeyW(key, 0)  # MAPVK_VK_TO_VSC
        if not scan_code:
            raise PickupBlocked("Windows 无法映射钓鱼快捷键")
        self._check_window(window, deadline_ns)
        self._send(
            Input(type=1, keyboard=KeyboardInput(scan_code=scan_code, flags=0x0008)),
            Input(type=1, keyboard=KeyboardInput(scan_code=scan_code, flags=0x000A)),
        )

    def _send(self, down: Input, up: Input) -> None:
        events = (Input * 2)(down, up)
        ctypes.set_last_error(0)
        sent = self.api.SendInput(len(events), events, ctypes.sizeof(Input))
        if sent != len(events):
            error = ctypes.get_last_error()
            if sent == 1:
                self.api.SendInput(1, ctypes.byref(events[1]), ctypes.sizeof(Input))
            raise RuntimeError(f"Windows 接收了 {sent}/2 个输入事件，错误码 {error}")

    def _check_window(self, window: GameWindow, deadline_ns: int) -> None:
        if self.stopped.is_set() or all(self._pressed(key) for key in (0x11, 0x12, ord("J"))):
            raise PickupBlocked("已按下急停")
        if time.monotonic_ns() >= deadline_ns:
            raise PickupBlocked("输入时机已过期")
        if self.desktop.foreground_window() != window:
            raise PickupBlocked("游戏窗口失焦或客户区已变化")

    def _check_target(self, window: GameWindow, point: wintypes.POINT, deadline_ns: int) -> None:
        self._check_window(window, deadline_ns)
        hit = self.api.WindowFromPoint(point)
        if not hit or self.api.GetAncestor(hit, 2) != window.handle:  # GA_ROOT
            raise PickupBlocked("确认点被其他窗口遮挡")
        if any(self._pressed(key) for key in (0x01, 0x02, VK_MBUTTON, 0x10, 0x11, 0x12)):
            raise PickupBlocked("用户正按住鼠标键或修饰键")

    def _pressed(self, key: int) -> bool:
        return self.api.GetAsyncKeyState(key) < 0
