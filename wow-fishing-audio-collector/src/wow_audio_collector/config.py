from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class HotkeyConfig:
    positive: str = "<ctrl>+<alt>+1"
    hard_negative: str = "<ctrl>+<alt>+2"
    undo: str = "<ctrl>+<alt>+z"
    pause_resume: str = "<ctrl>+<alt>+r"
    quit: str = "<ctrl>+<alt>+q"

    def as_dict(self) -> dict[str, str]:
        return {
            "positive": self.positive,
            "hard_negative": self.hard_negative,
            "undo": self.undo,
            "pause_resume": self.pause_resume,
            "quit": self.quit,
        }


@dataclass(frozen=True)
class RecorderConfig:
    data_dir: Path = Path("data")
    sample_rate: int = 16_000
    chunk_seconds: int = 60
    queue_seconds: int = 10
    device_index: int | None = None
    hotkeys: HotkeyConfig = HotkeyConfig()


def load_config(path: Path | None) -> RecorderConfig:
    if path is None:
        return RecorderConfig()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"无法读取配置文件 {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件不是有效 JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("配置文件根节点必须是 JSON 对象")

    allowed_keys = {
        "data_dir",
        "sample_rate",
        "chunk_seconds",
        "queue_seconds",
        "device_index",
        "hotkeys",
    }
    unknown_keys = sorted(set(raw) - allowed_keys)
    if unknown_keys:
        raise ConfigError(f"配置文件包含未知字段: {', '.join(unknown_keys)}")

    hotkeys = _load_hotkeys(raw.get("hotkeys", {}))
    config = RecorderConfig(
        data_dir=Path(raw.get("data_dir", "data")),
        sample_rate=_positive_int(raw.get("sample_rate", 16_000), "sample_rate"),
        chunk_seconds=_positive_int(raw.get("chunk_seconds", 60), "chunk_seconds"),
        queue_seconds=_positive_int(raw.get("queue_seconds", 10), "queue_seconds"),
        device_index=_optional_non_negative_int(raw.get("device_index"), "device_index"),
        hotkeys=hotkeys,
    )
    return config


def _load_hotkeys(value: Any) -> HotkeyConfig:
    if not isinstance(value, dict):
        raise ConfigError("hotkeys 必须是 JSON 对象")

    defaults = HotkeyConfig().as_dict()
    unknown_keys = sorted(set(value) - set(defaults))
    if unknown_keys:
        raise ConfigError(f"hotkeys 包含未知字段: {', '.join(unknown_keys)}")

    merged = defaults | value
    for name, hotkey in merged.items():
        if not isinstance(hotkey, str) or not hotkey.strip():
            raise ConfigError(f"热键 {name} 必须是非空字符串")
    if len(set(merged.values())) != len(merged):
        raise ConfigError("每个操作必须使用不同的热键")
    return HotkeyConfig(**merged)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{name} 必须是正整数")
    return value


def _optional_non_negative_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{name} 必须是非负整数或 null")
    return value

