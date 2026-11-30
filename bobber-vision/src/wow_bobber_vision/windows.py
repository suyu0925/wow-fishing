from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass

from PIL import Image, ImageGrab

from .vision import FRAMES_PER_BURST, Candidate, Rect


@dataclass(frozen=True)
class GameWindow:
    handle: int
    title: str
    bounds: Rect
    dpi: int


@dataclass(frozen=True)
class Burst:
    window: GameWindow
    frames: list[Image.Image]
    timestamps_ns: list[int]


class WindowsCapture:
    def __init__(self) -> None:
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        api = self.api
        api.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        api.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        api.GetForegroundWindow.restype = wintypes.HWND
        api.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        api.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        api.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        api.GetDpiForWindow.argtypes = [wintypes.HWND]
        api.GetDpiForWindow.restype = wintypes.UINT
        api.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        api.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        api.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT
        ]
        api.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        api.DispatchMessageW.restype = ctypes.c_ssize_t
        api.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        api.CreateWindowExW.restype = wintypes.HWND
        api.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        api.UpdateWindow.argtypes = [wintypes.HWND]
        api.DestroyWindow.argtypes = [wintypes.HWND]
        api.SetLayeredWindowAttributes.argtypes = [
            wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD
        ]
        self._previous_dpi = api.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not self._previous_dpi:
            raise ctypes.WinError(ctypes.get_last_error())
        self._hotkeys: list[int] = []
        self._markers: list[int] = []
        self._marker_window: GameWindow | None = None
        self._marker_until: float | None = None

    def __enter__(self) -> WindowsCapture:
        return self

    def __exit__(self, *exception: object) -> None:
        self.hide_marker()
        for hotkey_id in self._hotkeys:
            self.api.UnregisterHotKey(None, hotkey_id)
        self.api.SetThreadDpiAwarenessContext(self._previous_dpi)

    def register_hotkeys(
        self, *, include_bite: bool = False, stop_on_main: bool = True,
        include_landing: bool = True,
    ) -> None:
        for hotkey_id, key in enumerate("BNJK" if include_bite else "BNJ", start=1):
            if (key == "J" and not stop_on_main) or (key == "N" and not include_landing):
                continue
            # MOD_ALT | MOD_CONTROL | MOD_NOREPEAT
            if not self.api.RegisterHotKey(None, hotkey_id, 0x4003, ord(key)):
                if key == "K":
                    print("Ctrl+Alt+K 已被占用，本次无法记录人工上钩时间。", flush=True)
                    continue
                raise ValueError(f"无法注册 Ctrl+Alt+{key}，请关闭占用该快捷键的程序")
            self._hotkeys.append(hotkey_id)

    def next_hotkey(self) -> int | None:
        if self._marker_window is not None and (
            self.foreground_window() != self._marker_window
            or (self._marker_until is not None and time.monotonic() >= self._marker_until)
        ):
            self.hide_marker()
        message = wintypes.MSG()
        while self.api.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
            if message.message == 0x0312:  # WM_HOTKEY
                return int(message.wParam)
            self.api.DispatchMessageW(ctypes.byref(message))
        return None

    def foreground_window(self) -> GameWindow | None:
        handle = self.api.GetForegroundWindow()
        if not handle:
            return None
        title = ctypes.create_unicode_buffer(512)
        self.api.GetWindowTextW(handle, title, len(title))
        size = wintypes.RECT()
        origin = wintypes.POINT()
        if not self.api.GetClientRect(handle, ctypes.byref(size)):
            return None
        if not self.api.ClientToScreen(handle, ctypes.byref(origin)):
            return None
        if size.right <= 0 or size.bottom <= 0:
            return None
        bounds = (origin.x, origin.y, origin.x + size.right, origin.y + size.bottom)
        return GameWindow(handle, title.value, bounds, self.api.GetDpiForWindow(handle))

    def capture_burst(self, title_fragments: tuple[str, ...]) -> Burst:
        self.hide_marker()
        window = self.foreground_window()
        if window is None or not any(part in window.title.casefold() for part in title_fragments):
            raise ValueError("请先切到目标游戏窗口再按截图热键")
        frames = []
        timestamps = []
        for index in range(FRAMES_PER_BURST):
            if index:
                time.sleep(0.12)
            if self.foreground_window() != window:
                raise ValueError("截图时游戏窗口失去焦点或位置发生变化，请重试")
            timestamps.append(time.monotonic_ns())
            frame = ImageGrab.grab(bbox=window.bounds, all_screens=True)
            frames.append(frame.convert("RGB"))
        if self.foreground_window() != window:
            raise ValueError("截图时游戏窗口失去焦点或位置发生变化，请重试")
        return Burst(window, frames, timestamps)

    def show_marker(self, window: GameWindow, candidate: Candidate, *, seconds: float | None = None) -> bool:
        self.hide_marker()
        if self.foreground_window() != window:
            return False
        origin_x, origin_y, origin_right, origin_bottom = window.bounds
        width, height = origin_right - origin_x, origin_bottom - origin_y
        left, top, right, bottom = candidate.box
        x, y = candidate.point
        half_size = max(30, round(30 * window.dpi / 96))
        arm = half_size // 3
        thickness = 4
        left = max(0, min(left - 8, x - half_size))
        top = max(0, min(top - 8, y - half_size))
        right = min(width, max(right + 8, x + half_size + 1))
        bottom = min(height, max(bottom + 8, y + half_size + 1))
        parts = (
            (left, top, right, top + thickness),
            (left, bottom - thickness, right, bottom),
            (left, top, left + thickness, bottom),
            (right - thickness, top, right, bottom),
            (x - arm, y - 2, x + arm + 1, y + 2),
            (x - 2, y - arm, x + 2, y + arm + 1),
        )
        try:
            for padding, static_style in ((2, 4), (0, 6)):  # Black outline, then white
                for l, t, r, b in parts:
                    x1, y1 = max(0, l - padding), max(0, t - padding)
                    x2, y2 = min(width, r + padding), min(height, b + padding)
                    self._show_marker_part(
                        origin_x + x1, origin_y + y1, x2 - x1, y2 - y1, static_style
                    )
        except OSError:
            self.hide_marker()
            raise
        self._marker_window = window
        self._marker_until = None if seconds is None else time.monotonic() + seconds
        return True

    def _show_marker_part(self, x: int, y: int, width: int, height: int, style: int) -> None:
        # TOPMOST, TRANSPARENT, TOOLWINDOW, LAYERED, NOACTIVATE.
        marker = self.api.CreateWindowExW(
            0x080800A8, "STATIC", "", 0x80000000 | style,  # WS_POPUP
            x, y, width, height, None, None, None, None,
        )
        if not marker:
            raise ctypes.WinError(ctypes.get_last_error())
        self._markers.append(marker)
        if not self.api.SetLayeredWindowAttributes(marker, 0, 255, 2):
            raise ctypes.WinError(ctypes.get_last_error())
        # HWND_TOPMOST, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_SHOWWINDOW.
        if not self.api.SetWindowPos(marker, -1, 0, 0, 0, 0, 0x0053):
            raise ctypes.WinError(ctypes.get_last_error())
        self.api.UpdateWindow(marker)

    def hide_marker(self) -> None:
        for marker in self._markers:
            self.api.DestroyWindow(marker)
        self._markers.clear()
        self._marker_window = None
