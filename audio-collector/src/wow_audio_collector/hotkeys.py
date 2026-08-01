from __future__ import annotations

from collections.abc import Callable
from typing import Any


class HotkeyDependencyError(RuntimeError):
    pass


class HotkeyController:
    def __init__(self, callbacks: dict[str, Callable[[], None]]) -> None:
        self.callbacks = callbacks
        self._listener: Any = None

    def start(self) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise HotkeyDependencyError(
                "缺少 pynput，请先执行: python -m pip install -e ."
            ) from exc
        self._listener = keyboard.GlobalHotKeys(self.callbacks)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener.join(timeout=2)
            self._listener = None

