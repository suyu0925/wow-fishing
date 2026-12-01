from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .review import Review
from .vision import Rect
from .windows import GameWindow, WindowsCapture


WndProc = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)
REVIEW_IDLE_NS = 5_000_000_000


class WindowClass(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT), ("proc", WndProc), ("class_extra", ctypes.c_int),
        ("window_extra", ctypes.c_int), ("instance", wintypes.HINSTANCE),
        ("icon", wintypes.HANDLE), ("cursor", wintypes.HANDLE), ("background", wintypes.HBRUSH),
        ("menu", wintypes.LPCWSTR), ("name", wintypes.LPCWSTR),
    ]


class PaintStruct(ctypes.Structure):
    _fields_ = [
        ("dc", wintypes.HDC), ("erase", wintypes.BOOL), ("rect", wintypes.RECT),
        ("restore", wintypes.BOOL), ("update", wintypes.BOOL), ("reserved", ctypes.c_byte * 32),
    ]


class BitmapInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG),
        ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
        ("image_size", wintypes.DWORD), ("x_resolution", wintypes.LONG),
        ("y_resolution", wintypes.LONG), ("colors", wintypes.DWORD),
        ("important", wintypes.DWORD),
    ]


def _contains(box: Rect, x: int, y: int) -> bool:
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


@dataclass(frozen=True)
class ScreenshotView:
    box: Rect
    size: tuple[int, int]

    @classmethod
    def fit(cls, area: Rect, size: tuple[int, int]) -> ScreenshotView:
        left, top, right, bottom = area
        width, height = size
        scale = min((right - left) / width, (bottom - top) / height, 1.0)
        scaled_width, scaled_height = max(1, int(width * scale)), max(1, int(height * scale))
        x = left + (right - left - scaled_width) // 2
        y = top + (bottom - top - scaled_height) // 2
        return cls((x, y, x + scaled_width, y + scaled_height), size)

    def image_point(self, x: int, y: int) -> tuple[int, int] | None:
        if not _contains(self.box, x, y):
            return None
        left, top, right, bottom = self.box
        return (
            (x - left) * self.size[0] // (right - left),
            (y - top) * self.size[1] // (bottom - top),
        )

    def view_point(self, point: tuple[int, int]) -> tuple[int, int]:
        left, top, right, bottom = self.box
        return (
            left + int((point[0] + 0.5) * (right - left) / self.size[0]),
            top + int((point[1] + 0.5) * (bottom - top) / self.size[1]),
        )


class ReviewOverlay:
    def __init__(
        self, desktop: WindowsCapture, *, on_review: Callable[[dict | None], None] | None = None,
        on_timeout: Callable[[], None] | None = None,
    ) -> None:
        self.desktop = desktop
        self.on_review = on_review
        self.on_timeout = on_timeout
        self.idle_deadline_ns: int | None = None
        self.api = desktop.api
        self.gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel.GetModuleHandleW.restype = wintypes.HINSTANCE
        self.instance = kernel.GetModuleHandleW(None)
        self.name = f"WowBobberReview_{id(self):x}"
        self.proc = WndProc(self._dispatch)
        self.handle: int | None = None
        self.target: GameWindow | None = None
        self.review: Review | None = None
        self.failure: Exception | None = None
        self.frame: Image.Image | None = None
        self.base: Image.Image | None = None
        self.pixels = b""
        self.bitmap = BitmapInfo()
        self.buttons: dict[str, Rect] = {}
        self.view: ScreenshotView | None = None
        self.selected: tuple[int, int] | None = None
        self.viewing = False
        self.picking = False
        self.pressed: str | None = None
        self.status = ""

        api = self.api
        api.RegisterClassW.argtypes = [ctypes.POINTER(WindowClass)]
        api.RegisterClassW.restype = wintypes.ATOM
        api.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        api.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
        api.LoadCursorW.restype = wintypes.HANDLE
        api.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        api.DefWindowProcW.restype = ctypes.c_ssize_t
        api.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PaintStruct)]
        api.BeginPaint.restype = wintypes.HDC
        api.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PaintStruct)]
        api.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
        self.gdi.StretchDIBits.argtypes = [
            wintypes.HDC, *([ctypes.c_int] * 8), ctypes.c_char_p, ctypes.POINTER(BitmapInfo),
            wintypes.UINT, wintypes.DWORD,
        ]

        window_class = WindowClass()
        window_class.proc = self.proc
        window_class.instance = self.instance
        window_class.cursor = api.LoadCursorW(None, ctypes.c_void_p(32512))  # IDC_ARROW
        window_class.name = self.name
        if not api.RegisterClassW(ctypes.byref(window_class)):
            raise ctypes.WinError(ctypes.get_last_error())

    def __enter__(self) -> ReviewOverlay:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()
        self.api.UnregisterClassW(self.name, self.instance)

    def show(self, review: Review, target: GameWindow | None = None) -> bool:
        self.close()
        if target is not None and self.desktop.foreground_window() != target:
            return False
        self.target = target
        self.review = review
        self.viewing = target is None
        self.picking = False
        self.selected = None
        self.pressed = None
        self.status = "请核对浮标位置" if review.predicted is not None else "本轮未找到浮标"
        if self.viewing:
            latest = review.latest()
            if latest is not None:
                self.status = "已有复核记录，可再次标注"
                if latest.get("verdict") == "corrected" and latest.get("actual_point"):
                    self.selected = tuple(latest["actual_point"])
        try:
            self.handle = self.api.CreateWindowExW(
                0x08000088 if target else 0,   # WS_EX_NOACTIVATE | TOOLWINDOW | TOPMOST
                self.name, "浮标复核", 0x80000000, 0, 0, 1, 1,  # WS_POPUP
                None, None, self.instance, None,
            )
            if not self.handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self._layout()
        except (OSError, ValueError):
            self.close()
            raise
        if target is not None:
            self.idle_deadline_ns = time.monotonic_ns() + REVIEW_IDLE_NS
        return True

    def close(self) -> None:
        if self.handle:
            handle, self.handle = self.handle, None
            self.api.DestroyWindow(handle)
        if self.target is not None:
            self.desktop.hide_marker()
        self.target = None
        self.idle_deadline_ns = None
        self.review = None
        self.frame = self.base = None
        self.pixels = b""

    def update(self) -> None:
        if self.failure is not None:
            failure, self.failure = self.failure, None
            self.close()
            raise failure
        if self.target is not None and self.desktop.foreground_window() != self.target:
            self.close()
        elif self.idle_deadline_ns is not None and time.monotonic_ns() >= self.idle_deadline_ns:
            self.close()
            print("浮标复核 5 秒无操作，已跳过。", flush=True)
            if self.on_timeout is not None:
                self.on_timeout()

    def _layout(self) -> None:
        assert self.review is not None
        scale = min(2.0, max(1.0, self.target.dpi / 96)) if self.target else 1.0
        if self.target:
            left, top, right, bottom = self.target.bounds
        else:
            left, top = 0, 0
            right, bottom = self.api.GetSystemMetrics(0), self.api.GetSystemMetrics(1)
        available_width, available_height = right - left, bottom - top
        header = min(round(82 * scale), max(48, available_height // 4))
        if self.viewing:
            width = available_width if self.target else min(1280, available_width - 48)
            height = available_height if self.target else min(850, available_height - 90)
        else:
            width = min(round(536 * scale), available_width)
            height = header

        self.base = Image.new("RGB", (width, height), "#111b23")
        self.view = None
        if self.viewing:
            if self.frame is None:
                with Image.open(self.review.screenshot) as image:
                    self.frame = image.convert("RGB")
            self.view = ScreenshotView.fit((0, header, width, height), self.review.image_size)
            x, y, x2, y2 = self.view.box
            self.base.paste(self.frame.resize((x2 - x, y2 - y), Image.Resampling.LANCZOS), (x, y))
        self._paint_toolbar(header, scale)
        x = left + (available_width - width) // 2
        y = top + (0 if self.target else (available_height - height) // 2)
        insert_after = -1 if self.target else 0  # HWND_TOPMOST or HWND_TOP
        flags = 0x0050 if self.target else 0x0040  # SWP_SHOWWINDOW, optionally SWP_NOACTIVATE
        if not self.api.SetWindowPos(self.handle, insert_after, x, y, width, height, flags):
            raise ctypes.WinError(ctypes.get_last_error())
        self._refresh()

    def _paint_toolbar(self, header: int, scale: float) -> None:
        assert self.base is not None and self.review is not None
        toolbar_width = min(self.base.width, round(536 * scale))
        left = (self.base.width - toolbar_width) // 2
        draw = ImageDraw.Draw(self.base)
        font_path = Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"
        font = ImageFont.truetype(str(font_path), max(12, round(16 * scale)))
        if self.picking:
            choices = (("save", "保存位置"), ("back", "返回"), ("skip", "跳过"))
        else:
            choices = (
                ("correct", "识别正确"), ("fix", "修正位置"),
                ("no_bobber", "没有浮标"), ("skip", "跳过"),
            )
        gap = max(5, round(8 * scale))
        button_width = (toolbar_width - (len(choices) + 1) * gap) // len(choices)
        button_y = round(header * 0.45)
        draw.text((left + toolbar_width // 2, button_y // 2), self.status,
                  fill="#dce8ee", font=font, anchor="mm")
        self.buttons.clear()
        for index, (action, label) in enumerate(choices):
            x = left + gap + index * (button_width + gap)
            box = (x, button_y, x + button_width, header - gap)
            enabled = not (
                (action == "correct" and self.review.predicted is None)
                or (action == "save" and self.selected is None)
            )
            color = "#226b55" if action in {"correct", "save"} else "#304554"
            draw.rounded_rectangle(box, radius=5, fill=color if enabled else "#263039")
            draw.text(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), label,
                      fill="#f5fbfb" if enabled else "#859199", font=font, anchor="mm")
            if enabled:
                self.buttons[action] = box

    def _refresh(self) -> None:
        assert self.base is not None and self.review is not None
        image = self.base.copy()
        if self.view is not None:
            draw = ImageDraw.Draw(image)
            for point, color in ((self.review.predicted, "#ffd175"), (self.selected, "#75f3cf")):
                if point is not None:
                    x, y = self.view.view_point(point)
                    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline="#111b23", width=5)
                    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=color, width=2)
                    draw.line((x - 5, y, x + 5, y), fill=color, width=2)
                    draw.line((x, y - 5, x, y + 5), fill=color, width=2)
        width, height = image.size
        self.bitmap = BitmapInfo(ctypes.sizeof(BitmapInfo), width, -height, 1, 32)
        self.pixels = image.tobytes("raw", "BGRX")
        self.api.InvalidateRect(self.handle, None, False)
        self.api.UpdateWindow(self.handle)

    def _hit(self, x: int, y: int) -> str | None:
        for action, box in self.buttons.items():
            if _contains(box, x, y):
                return action
        if self.picking and self.view is not None and _contains(self.view.box, x, y):
            return "point"
        return None

    def _click(self, action: str, x: int, y: int) -> None:
        assert self.review is not None
        if action == "skip":
            self.close()
            if self.on_review is not None:
                self.on_review(None)
            return
        if self.idle_deadline_ns is not None:
            self.idle_deadline_ns = time.monotonic_ns() + REVIEW_IDLE_NS
        if action == "fix":
            self.viewing = self.picking = True
            self.status = "在截图上点击真实浮标的中心"
        elif action == "back":
            self.viewing = self.target is None
            self.picking = False
            self.selected = None
            self.status = "请核对浮标位置"
        elif action == "point":
            assert self.view is not None
            self.selected = self.view.image_point(x, y)
            self.status = f"已选坐标 {self.selected}，可重新点击或保存"
        else:
            try:
                verdict = "corrected" if action == "save" else action
                record = self.review.save(verdict, self.selected)
            except OSError as exc:
                self.status = "保存失败，请重试"
                print(f"保存复核失败：{exc}", flush=True)
            else:
                print(f"已保存浮标复核 {record['verdict']} {record['actual_point'] or ''}", flush=True)
                self.close()
                if self.on_review is not None:
                    self.on_review(record)
                return
        self._layout()

    def _dispatch(self, handle: int, message: int, wparam: int, lparam: int) -> int:
        try:
            if message == 0x000F:  # WM_PAINT
                paint = PaintStruct()
                dc = self.api.BeginPaint(handle, ctypes.byref(paint))
                try:
                    if self.pixels:
                        width, height = self.bitmap.width, -self.bitmap.height
                        self.gdi.StretchDIBits(
                            dc, 0, 0, width, height, 0, 0, width, height,
                            self.pixels, ctypes.byref(self.bitmap), 0, 0x00CC0020,
                        )
                finally:
                    self.api.EndPaint(handle, ctypes.byref(paint))
                return 0
            if message == 0x0014:  # WM_ERASEBKGND
                return 1
            if message == 0x0021 and self.target is not None:  # WM_MOUSEACTIVATE
                return 3  # MA_NOACTIVATE: the overlay still receives the click.
            if message == 0x0010 or (message == 0x0100 and wparam == 27):  # Close or Escape
                if self.review is not None:
                    self._click("skip", 0, 0)
                else:
                    self.close()
                return 0
            if message in (0x0201, 0x0202):  # Left button down and up
                x = ctypes.c_short(lparam & 0xFFFF).value
                y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
                action = self._hit(x, y)
                if message == 0x0201:
                    self.pressed = action
                else:
                    pressed, self.pressed = self.pressed, None
                    if action is not None and action == pressed:
                        self.update()
                        if self.handle:
                            self._click(action, x, y)
                return 0
        except Exception as exc:
            self.failure = exc
            return 0
        return self.api.DefWindowProcW(handle, message, wparam, lparam)
