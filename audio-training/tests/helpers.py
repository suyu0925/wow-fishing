from __future__ import annotations

import csv
import json
import wave
from pathlib import Path

import numpy as np

from wow_audio_training.config import TrainingConfig, load_config
from wow_audio_training.data import MANIFEST_FIELDS


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def sine(frequency: float, frames: int = 32_000, amplitude: int = 8_000) -> np.ndarray:
    time = np.arange(frames) / 16_000.0
    return np.rint(amplitude * np.sin(2.0 * np.pi * frequency * time)).astype(np.int16)


def make_session(
    root: Path,
    session_id: str,
    mode: str,
    *,
    positive_count: int = 0,
    hard_negative_count: int = 0,
    verified_negative_count: int = 0,
    note: str = "测试场景",
) -> None:
    session_dir = root / "sessions" / session_id
    dataset_dir = root / "dataset" / session_id
    frames = 64_000
    raw = sine(300.0, frames)
    write_wav(session_dir / "audio" / "audio_0001.wav", raw)
    metadata = {
        "schema_version": 1,
        "session_id": session_id,
        "status": "completed",
        "mode": mode,
        "note": note,
        "audio": {
            "sample_rate": 16_000,
            "channels": 1,
            "sample_width_bytes": 2,
        },
        "audio_stats": {
            "sample_rate": 16_000,
            "frames": frames,
            "dropped_frames": 0,
            "chunks": [
                {
                    "file": "audio_0001.wav",
                    "start_sample": 0,
                    "frames": frames,
                }
            ],
        },
    }
    (session_dir / "session.json").write_text(json.dumps(metadata), encoding="utf-8")

    events = []
    rows = []
    for index in range(positive_count):
        event_id = f"positive-{index}"
        sample = 24_000 + index * 1_000
        events.append(_label_event(event_id, "positive", sample))
        rows.append(
            _row(
                dataset_dir,
                session_id,
                event_id,
                "positive",
                sine(1_000.0),
                sample - 24_000,
                sample + 8_000,
            )
        )
    for index in range(hard_negative_count):
        event_id = f"hard-negative-{index}"
        sample = 32_000 + index * 1_000
        events.append(_label_event(event_id, "hard_negative", sample))
        rows.append(
            _row(
                dataset_dir,
                session_id,
                event_id,
                "hard_negative",
                sine(200.0),
                sample - 24_000,
                sample + 8_000,
            )
        )
    for index in range(verified_negative_count):
        start = index * 32_000
        rows.append(
            _row(
                dataset_dir,
                session_id,
                f"auto_{index + 1:06d}",
                "verified_negative",
                sine(200.0),
                start,
                start + 32_000,
            )
        )
    (session_dir / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with (dataset_dir / "manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_config(root: Path, excluded: list[dict[str, str]] | None = None) -> Path:
    value = {
        "schema_version": 1,
        "dataset_dir": "dataset",
        "sessions_dir": "sessions",
        "output_dir": "output",
        "seed": 42,
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "excluded_sessions": excluded or [],
    }
    path = root / "training.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def load_test_config(root: Path) -> TrainingConfig:
    return load_config(write_config(root))


def _label_event(event_id: str, label: str, sample: int) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "label",
        "event_id": event_id,
        "label": label,
        "source": "hotkey",
        "sample": sample,
    }


def _row(
    dataset_dir: Path,
    session_id: str,
    event_id: str,
    label: str,
    samples: np.ndarray,
    requested_start: int,
    requested_end: int,
) -> dict[str, object]:
    clip_path = Path("clips") / label / f"{event_id}.wav"
    write_wav(dataset_dir / clip_path, samples)
    actual_start = max(0, requested_start)
    actual_end = min(64_000, requested_end)
    return {
        "clip_path": clip_path.as_posix(),
        "label": label,
        "binary_target": 1 if label == "positive" else 0,
        "session_id": session_id,
        "event_id": event_id,
        "source": "negative-only" if label == "verified_negative" else "hotkey",
        "requested_start_sample": requested_start,
        "requested_end_sample": requested_end,
        "actual_start_sample": actual_start,
        "actual_end_sample": actual_end,
        "padded_left_frames": actual_start - requested_start,
        "padded_right_frames": requested_end - actual_end,
        "sample_rate": 16_000,
    }
