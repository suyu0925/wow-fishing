from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


def local_now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class EventLog:
    def __init__(self, path: Path, sample_rate: int) -> None:
        self.path = path
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._active_labels: list[str] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8", newline="\n")

    def append_label(
        self,
        label: str,
        sample: int,
        monotonic_ns: int,
        source: str = "hotkey",
    ) -> dict[str, Any]:
        event = {
            "schema_version": 1,
            "kind": "label",
            "event_id": uuid.uuid4().hex,
            "label": label,
            "source": source,
            "sample": sample,
            "audio_time_s": round(sample / self.sample_rate, 6),
            "monotonic_ns": monotonic_ns,
            "wall_time": local_now_iso(),
        }
        with self._lock:
            self._write(event)
            self._active_labels.append(event["event_id"])
        return event

    def append_control(
        self,
        action: str,
        sample: int,
        monotonic_ns: int,
    ) -> dict[str, Any]:
        event = {
            "schema_version": 1,
            "kind": "control",
            "event_id": uuid.uuid4().hex,
            "action": action,
            "sample": sample,
            "audio_time_s": round(sample / self.sample_rate, 6),
            "monotonic_ns": monotonic_ns,
            "wall_time": local_now_iso(),
        }
        with self._lock:
            self._write(event)
        return event

    def undo_last_label(self, sample: int, monotonic_ns: int) -> str | None:
        with self._lock:
            if not self._active_labels:
                return None
            target_event_id = self._active_labels.pop()
            event = {
                "schema_version": 1,
                "kind": "undo",
                "event_id": uuid.uuid4().hex,
                "target_event_id": target_event_id,
                "sample": sample,
                "audio_time_s": round(sample / self.sample_rate, 6),
                "monotonic_ns": monotonic_ns,
                "wall_time": local_now_iso(),
            }
            self._write(event)
            return target_event_id

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()
                self._file.close()

    def _write(self, event: dict[str, Any]) -> None:
        self._file.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        self._file.write("\n")
        self._file.flush()
        os.fsync(self._file.fileno())


def read_active_labels(path: Path) -> list[dict[str, Any]]:
    active: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"无法读取事件文件 {path}: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"事件文件第 {line_number} 行不是有效 JSON") from exc

        kind = event.get("kind")
        if kind == "label":
            event_id = event.get("event_id")
            if not isinstance(event_id, str):
                raise ValueError(f"事件文件第 {line_number} 行缺少 event_id")
            active[event_id] = event
            order.append(event_id)
        elif kind == "undo":
            target_event_id = event.get("target_event_id")
            if isinstance(target_event_id, str):
                active.pop(target_event_id, None)

    return [active[event_id] for event_id in order if event_id in active]

