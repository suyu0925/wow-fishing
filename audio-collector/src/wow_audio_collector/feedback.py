from __future__ import annotations

import ctypes
import os
import queue
import threading
from typing import Any, Literal


FeedbackTone = Literal["positive", "hard-negative", "info", "warning", "error"]


class OverlayError(RuntimeError):
    pass


class ScreenOverlay:
    """Small, non-activating Win32 overlay used for hotkey feedback."""

    _SHOW_MESSAGE = 0x8001
    _DISPLAY_MILLISECONDS = 1_400
    _WIDTH = 720
    _HEIGHT = 96

    def __init__(self) -> None:
        self._messages: queue.Queue[tuple[str, FeedbackTone]] = queue.Queue()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._window_handle: int | None = None
        self._start_error: BaseException | None = None
        self._current_text = ""
        self._current_tone: FeedbackTone = "info"

    def start(self) -> None:
        if os.name != "nt":
            raise OverlayError("屏幕提示层仅支持 Windows")
        if self._thread is not None:
            return

        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(
            target=self._run_windows,
            name="screen-feedback-overlay",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise OverlayError("启动屏幕提示层超时")
        if self._start_error is not None:
            error = self._start_error
            self._thread = None
            raise OverlayError(f"无法启动屏幕提示层: {error}") from error

    def show(self, text: str, tone: FeedbackTone = "info") -> None:
        window_handle = self._window_handle
        if window_handle is None:
            return
        self._messages.put((text, tone))
        ctypes.windll.user32.PostMessageW(
            window_handle, self._SHOW_MESSAGE, 0, 0
        )

    def stop(self, linger_seconds: float = 0.0) -> None:
        thread = self._thread
        if thread is None:
            return
        if linger_seconds > 0:
            threading.Event().wait(linger_seconds)
        window_handle = self._window_handle
        if window_handle is not None:
            ctypes.windll.user32.PostMessageW(window_handle, 0x0010, 0, 0)
        thread.join(timeout=2)
        self._thread = None
        self._window_handle = None

    def _run_windows(self) -> None:
        from ctypes import wintypes

        wndproc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t,
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )

        class WindowClass(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", wndproc_type),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HANDLE),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        class PaintStruct(ctypes.Structure):
            _fields_ = [
                ("hdc", wintypes.HDC),
                ("fErase", wintypes.BOOL),
                ("rcPaint", wintypes.RECT),
                ("fRestore", wintypes.BOOL),
                ("fIncUpdate", wintypes.BOOL),
                ("rgbReserved", ctypes.c_byte * 32),
            ]

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        kernel32 = ctypes.windll.kernel32
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE
        user32.RegisterClassW.argtypes = [ctypes.POINTER(WindowClass)]
        user32.RegisterClassW.restype = wintypes.ATOM
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.HWND,
            wintypes.HMENU,
            wintypes.HINSTANCE,
            wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DefWindowProcW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.DefWindowProcW.restype = ctypes.c_ssize_t
        user32.PostMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.SetLayeredWindowAttributes.argtypes = [
            wintypes.HWND,
            wintypes.COLORREF,
            wintypes.BYTE,
            wintypes.DWORD,
        ]
        user32.InvalidateRect.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.RECT),
            wintypes.BOOL,
        ]
        user32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PaintStruct)]
        user32.BeginPaint.restype = wintypes.HDC
        user32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PaintStruct)]
        user32.FillRect.argtypes = [
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.HBRUSH,
        ]
        user32.DrawTextW.argtypes = [
            wintypes.HDC,
            wintypes.LPCWSTR,
            ctypes.c_int,
            ctypes.POINTER(wintypes.RECT),
            wintypes.UINT,
        ]
        gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
        gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
        gdi32.DeleteObject.argtypes = [wintypes.HANDLE]
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HANDLE]
        gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
        gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
        gdi32.CreateFontW.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPCWSTR,
        ]
        gdi32.CreateFontW.restype = wintypes.HANDLE
        instance = kernel32.GetModuleHandleW(None)
        class_name = f"WowFishingAudioFeedback_{id(self):x}"
        font = None
        atom = 0

        def window_proc(
            window_handle: int, message: int, wparam: int, lparam: int
        ) -> int:
            if message == self._SHOW_MESSAGE:
                self._consume_latest_message()
                self._position_window(user32, window_handle, wintypes.RECT)
                user32.InvalidateRect(window_handle, None, True)
                user32.ShowWindow(window_handle, 4)  # SW_SHOWNOACTIVATE
                user32.SetTimer(
                    window_handle, 1, self._DISPLAY_MILLISECONDS, None
                )
                return 0
            if message == 0x0113 and wparam == 1:  # WM_TIMER
                user32.KillTimer(window_handle, 1)
                user32.ShowWindow(window_handle, 0)
                return 0
            if message == 0x000F:  # WM_PAINT
                paint = PaintStruct()
                device_context = user32.BeginPaint(window_handle, ctypes.byref(paint))
                try:
                    rectangle = wintypes.RECT()
                    user32.GetClientRect(window_handle, ctypes.byref(rectangle))
                    red, green, blue = self._background_color()
                    brush = gdi32.CreateSolidBrush(red | (green << 8) | (blue << 16))
                    try:
                        user32.FillRect(device_context, ctypes.byref(rectangle), brush)
                    finally:
                        gdi32.DeleteObject(brush)

                    rectangle.left += 24
                    rectangle.right -= 24
                    gdi32.SetBkMode(device_context, 1)  # TRANSPARENT
                    gdi32.SetTextColor(device_context, 0x00FFFFFF)
                    if font is not None:
                        gdi32.SelectObject(device_context, font)
                    user32.DrawTextW(
                        device_context,
                        self._current_text,
                        -1,
                        ctypes.byref(rectangle),
                        0x00000001 | 0x00000004 | 0x00000020,
                    )  # DT_CENTER | DT_VCENTER | DT_SINGLELINE
                finally:
                    user32.EndPaint(window_handle, ctypes.byref(paint))
                return 0
            if message == 0x0010:  # WM_CLOSE
                user32.DestroyWindow(window_handle)
                return 0
            if message == 0x0002:  # WM_DESTROY
                user32.PostQuitMessage(0)
                return 0
            if message == 0x0014:  # WM_ERASEBKGND
                return 1
            if message == 0x0084:  # WM_NCHITTEST
                return -1  # HTTRANSPARENT
            if message == 0x0021:  # WM_MOUSEACTIVATE
                return 3  # MA_NOACTIVATE
            return user32.DefWindowProcW(window_handle, message, wparam, lparam)

        wndproc = wndproc_type(window_proc)
        try:
            window_class = WindowClass()
            window_class.lpfnWndProc = wndproc
            window_class.hInstance = instance
            window_class.lpszClassName = class_name
            atom = user32.RegisterClassW(ctypes.byref(window_class))
            if not atom:
                raise ctypes.WinError()

            extended_style = (
                0x00000008  # WS_EX_TOPMOST
                | 0x00000020  # WS_EX_TRANSPARENT
                | 0x00000080  # WS_EX_TOOLWINDOW
                | 0x00080000  # WS_EX_LAYERED
                | 0x08000000  # WS_EX_NOACTIVATE
            )
            window_handle = user32.CreateWindowExW(
                extended_style,
                class_name,
                "",
                0x80000000,  # WS_POPUP
                0,
                0,
                self._WIDTH,
                self._HEIGHT,
                None,
                None,
                instance,
                None,
            )
            if not window_handle:
                raise ctypes.WinError()
            self._window_handle = int(window_handle)
            user32.SetLayeredWindowAttributes(window_handle, 0, 235, 0x00000002)
            font = gdi32.CreateFontW(
                -30,
                0,
                0,
                0,
                700,
                0,
                0,
                0,
                1,
                0,
                0,
                5,
                0,
                "Microsoft YaHei UI",
            )
            self._ready.set()

            message = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(message))
                user32.DispatchMessageW(ctypes.byref(message))
        except BaseException as exc:
            self._start_error = exc
            self._ready.set()
        finally:
            self._window_handle = None
            if font:
                gdi32.DeleteObject(font)
            if atom:
                user32.UnregisterClassW(class_name, instance)

    def _consume_latest_message(self) -> None:
        while True:
            try:
                self._current_text, self._current_tone = self._messages.get_nowait()
            except queue.Empty:
                return

    def _position_window(
        self, user32: Any, window_handle: int, rect_type: type[Any]
    ) -> None:
        rectangle = rect_type()
        foreground = user32.GetForegroundWindow()
        has_target = bool(
            foreground
            and int(foreground) != window_handle
            and user32.GetWindowRect(foreground, ctypes.byref(rectangle))
            and rectangle.right > rectangle.left
            and rectangle.bottom > rectangle.top
        )
        if has_target:
            left, top = rectangle.left, rectangle.top
            target_width = rectangle.right - rectangle.left
            target_height = rectangle.bottom - rectangle.top
        else:
            left = top = 0
            target_width = user32.GetSystemMetrics(0)
            target_height = user32.GetSystemMetrics(1)

        width = min(self._WIDTH, max(320, target_width - 40))
        x = left + (target_width - width) // 2
        y = top + (target_height - self._HEIGHT) // 2
        user32.SetWindowPos(
            window_handle,
            -1,
            x,
            y,
            width,
            self._HEIGHT,
            0x0010 | 0x0040,
        )  # SWP_NOACTIVATE | SWP_SHOWWINDOW

    def _background_color(self) -> tuple[int, int, int]:
        return {
            "positive": (22, 101, 73),
            "hard-negative": (151, 94, 18),
            "info": (37, 72, 110),
            "warning": (151, 94, 18),
            "error": (153, 45, 53),
        }[self._current_tone]
