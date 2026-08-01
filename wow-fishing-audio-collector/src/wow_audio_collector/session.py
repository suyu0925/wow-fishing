from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .events import EventLog, local_now_iso


class RecordingSession:
    def __init__(self, directory: Path, metadata: dict[str, Any]) -> None:
        self.directory = directory
        self.audio_directory = directory / "audio"
        self.metadata_path = directory / "session.json"
        self.events_path = directory / "events.jsonl"
        self.metadata = metadata
        self.event_log = EventLog(self.events_path, metadata["audio"]["sample_rate"])

    @classmethod
    def create(
        cls,
        data_dir: Path,
        mode: str,
        audio_metadata: dict[str, Any],
        hotkeys: dict[str, str],
        note: str | None = None,
    ) -> "RecordingSession":
        if mode not in {"fishing", "negative-only"}:
            raise ValueError(f"不支持的会话模式: {mode}")

        now = datetime.now().astimezone()
        session_id = f"{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        directory = data_dir / "sessions" / session_id
        audio_directory = directory / "audio"
        audio_directory.mkdir(parents=True, exist_ok=False)

        metadata: dict[str, Any] = {
            "schema_version": 1,
            "session_id": session_id,
            "status": "recording",
            "mode": mode,
            "created_at": local_now_iso(),
            "audio": audio_metadata,
            "hotkeys": hotkeys,
            "note": note or "",
        }
        session = cls(directory, metadata)
        session._write_metadata()
        return session

    def label(self, label: str, sample: int) -> dict[str, Any]:
        return self.event_log.append_label(label, sample, time.monotonic_ns())

    def control(self, action: str, sample: int) -> dict[str, Any]:
        return self.event_log.append_control(action, sample, time.monotonic_ns())

    def undo(self, sample: int) -> str | None:
        return self.event_log.undo_last_label(sample, time.monotonic_ns())

    def finalize(
        self,
        status: str,
        audio_stats: dict[str, Any],
        error: str | None = None,
    ) -> None:
        self.metadata["status"] = status
        self.metadata["ended_at"] = local_now_iso()
        self.metadata["audio_stats"] = audio_stats
        if error:
            self.metadata["error"] = error
        self._write_metadata()

    def close(self) -> None:
        self.event_log.close()

    def _write_metadata(self) -> None:
        temporary_path = self.metadata_path.with_suffix(".json.tmp")
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(self.metadata, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, self.metadata_path)

