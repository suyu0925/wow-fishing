from __future__ import annotations

import csv
import json
import os
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .events import read_active_labels


class DatasetBuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class WaveChunk:
    path: Path
    start_sample: int
    frames: int

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.frames


@dataclass(frozen=True)
class BuildSummary:
    dataset_dir: Path
    manifest_path: Path
    sample_rate: int
    total_audio_frames: int
    counts: dict[str, int]


class WaveTimeline:
    def __init__(self, audio_dir: Path) -> None:
        paths = sorted(audio_dir.glob("audio_*.wav"))
        if not paths:
            raise DatasetBuildError(f"没有在 {audio_dir} 中找到音频分段")

        chunks: list[WaveChunk] = []
        sample_rate: int | None = None
        next_start = 0
        for path in paths:
            try:
                with wave.open(str(path), "rb") as reader:
                    if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
                        raise DatasetBuildError(
                            f"音频必须是单声道 16-bit PCM: {path}"
                        )
                    chunk_rate = reader.getframerate()
                    if sample_rate is None:
                        sample_rate = chunk_rate
                    elif chunk_rate != sample_rate:
                        raise DatasetBuildError(f"音频分段采样率不一致: {path}")
                    frames = reader.getnframes()
            except (OSError, wave.Error) as exc:
                raise DatasetBuildError(f"无法读取音频分段 {path}: {exc}") from exc
            chunks.append(WaveChunk(path, next_start, frames))
            next_start += frames

        assert sample_rate is not None
        self.chunks = chunks
        self.sample_rate = sample_rate
        self.total_frames = next_start

    def read_frames(self, start_sample: int, end_sample: int) -> bytes:
        if start_sample < 0 or end_sample < start_sample:
            raise ValueError("音频读取范围无效")
        if end_sample > self.total_frames:
            raise ValueError("音频读取范围超过会话长度")

        parts: list[bytes] = []
        expected_frames = end_sample - start_sample
        for chunk in self.chunks:
            overlap_start = max(start_sample, chunk.start_sample)
            overlap_end = min(end_sample, chunk.end_sample)
            if overlap_start >= overlap_end:
                continue
            local_start = overlap_start - chunk.start_sample
            frame_count = overlap_end - overlap_start
            with wave.open(str(chunk.path), "rb") as reader:
                reader.setpos(local_start)
                parts.append(reader.readframes(frame_count))

        data = b"".join(parts)
        if len(data) != expected_frames * 2:
            raise DatasetBuildError(
                f"期望读取 {expected_frames} 帧，实际读取 {len(data) // 2} 帧"
            )
        return data


def build_dataset(
    session_dir: Path,
    output_dir: Path | None = None,
    pre_seconds: float = 1.5,
    post_seconds: float = 0.5,
    negative_window_seconds: float = 2.0,
    negative_hop_seconds: float = 2.0,
    negative_exclusion_seconds: float = 1.0,
) -> BuildSummary:
    _validate_seconds("pre_seconds", pre_seconds, allow_zero=True)
    _validate_seconds("post_seconds", post_seconds, allow_zero=True)
    _validate_seconds("negative_window_seconds", negative_window_seconds)
    _validate_seconds("negative_hop_seconds", negative_hop_seconds)
    _validate_seconds(
        "negative_exclusion_seconds", negative_exclusion_seconds, allow_zero=True
    )

    metadata = _load_session_metadata(session_dir / "session.json")
    session_id = metadata.get("session_id")
    mode = metadata.get("mode")
    if not isinstance(session_id, str) or not session_id:
        raise DatasetBuildError("session.json 缺少 session_id")
    if mode not in {"fishing", "negative-only"}:
        raise DatasetBuildError(f"session.json 包含未知模式: {mode}")

    timeline = WaveTimeline(session_dir / "audio")
    events_path = session_dir / "events.jsonl"
    try:
        active_events = read_active_labels(events_path)
    except ValueError as exc:
        raise DatasetBuildError(str(exc)) from exc

    audio_stats = metadata.get("audio_stats")
    if (
        active_events
        and isinstance(audio_stats, dict)
        and audio_stats.get("peak_amplitude") == 0
    ):
        raise DatasetBuildError(
            "会话包含手工标注，但没有捕获到任何非静音音频；"
            "请检查输出设备后重新采集"
        )

    if output_dir is None:
        data_dir = session_dir.parent.parent
        dataset_dir = data_dir / "dataset" / session_id
    else:
        dataset_dir = output_dir
    resolved_dataset = dataset_dir.resolve()
    sessions_root = session_dir.resolve().parent
    if resolved_dataset == sessions_root or sessions_root in resolved_dataset.parents:
        raise DatasetBuildError("数据集输出目录不能位于原始会话根目录内")
    dataset_dir = resolved_dataset
    clips_dir = dataset_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    sample_rate = timeline.sample_rate
    pre_frames = round(pre_seconds * sample_rate)
    post_frames = round(post_seconds * sample_rate)
    rows: list[dict[str, Any]] = []
    excluded_ranges: list[tuple[int, int]] = []

    for event in active_events:
        label = event.get("label")
        if label not in {"positive", "hard_negative"}:
            continue
        sample = event.get("sample")
        event_id = event.get("event_id")
        if isinstance(sample, bool) or not isinstance(sample, int) or sample < 0:
            raise DatasetBuildError(f"标注 {event_id} 的 sample 无效")
        if not isinstance(event_id, str) or not event_id:
            raise DatasetBuildError("标注缺少 event_id")

        requested_start = sample - pre_frames
        requested_end = sample + post_frames
        row = _write_clip(
            timeline=timeline,
            dataset_dir=dataset_dir,
            session_id=session_id,
            label=label,
            clip_name=f"{label}_{event_id[:12]}.wav",
            requested_start=requested_start,
            requested_end=requested_end,
            event_id=event_id,
            source="hotkey",
        )
        rows.append(row)

        exclusion = round(negative_exclusion_seconds * sample_rate)
        excluded_ranges.append(
            (
                max(0, requested_start - exclusion),
                min(timeline.total_frames, requested_end + exclusion),
            )
        )

    if mode == "negative-only":
        window_frames = round(negative_window_seconds * sample_rate)
        hop_frames = round(negative_hop_seconds * sample_rate)
        start_sample = 0
        auto_index = 0
        while start_sample + window_frames <= timeline.total_frames:
            end_sample = start_sample + window_frames
            if not _overlaps_any(start_sample, end_sample, excluded_ranges):
                auto_index += 1
                rows.append(
                    _write_clip(
                        timeline=timeline,
                        dataset_dir=dataset_dir,
                        session_id=session_id,
                        label="verified_negative",
                        clip_name=f"verified_negative_auto_{auto_index:06d}.wav",
                        requested_start=start_sample,
                        requested_end=end_sample,
                        event_id=f"auto_{auto_index:06d}",
                        source="negative-only",
                    )
                )
            start_sample += hop_frames

    manifest_path = dataset_dir / "manifest.csv"
    _write_manifest(manifest_path, rows)
    counts = dict(Counter(str(row["label"]) for row in rows))
    return BuildSummary(
        dataset_dir=dataset_dir,
        manifest_path=manifest_path,
        sample_rate=sample_rate,
        total_audio_frames=timeline.total_frames,
        counts=counts,
    )


def _write_clip(
    timeline: WaveTimeline,
    dataset_dir: Path,
    session_id: str,
    label: str,
    clip_name: str,
    requested_start: int,
    requested_end: int,
    event_id: str,
    source: str,
) -> dict[str, Any]:
    if requested_end <= requested_start:
        raise DatasetBuildError("样本窗口长度必须大于零")

    actual_start = min(timeline.total_frames, max(0, requested_start))
    actual_end = min(timeline.total_frames, max(0, requested_end))
    if actual_end < actual_start:
        actual_end = actual_start
    padded_left = actual_start - requested_start
    padded_right = requested_end - actual_end
    pcm = b"\x00\x00" * padded_left
    pcm += timeline.read_frames(actual_start, actual_end)
    pcm += b"\x00\x00" * padded_right

    label_dir = dataset_dir / "clips" / label
    label_dir.mkdir(parents=True, exist_ok=True)
    clip_path = label_dir / clip_name
    with wave.open(str(clip_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(timeline.sample_rate)
        writer.writeframes(pcm)

    binary_target = 1 if label == "positive" else 0
    return {
        "clip_path": clip_path.relative_to(dataset_dir).as_posix(),
        "label": label,
        "binary_target": binary_target,
        "session_id": session_id,
        "event_id": event_id,
        "source": source,
        "requested_start_sample": requested_start,
        "requested_end_sample": requested_end,
        "actual_start_sample": actual_start,
        "actual_end_sample": actual_end,
        "padded_left_frames": padded_left,
        "padded_right_frames": padded_right,
        "sample_rate": timeline.sample_rate,
    }


def _load_session_metadata(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DatasetBuildError(f"无法读取 {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetBuildError(f"{path} 不是有效 JSON") from exc
    if not isinstance(value, dict):
        raise DatasetBuildError("session.json 根节点必须是 JSON 对象")
    return value


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "clip_path",
        "label",
        "binary_target",
        "session_id",
        "event_id",
        "source",
        "requested_start_sample",
        "requested_end_sample",
        "actual_start_sample",
        "actual_end_sample",
        "padded_left_frames",
        "padded_right_frames",
        "sample_rate",
    ]
    temporary_path = path.with_suffix(".csv.tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def _overlaps_any(
    start_sample: int,
    end_sample: int,
    ranges: list[tuple[int, int]],
) -> bool:
    return any(start_sample < range_end and end_sample > range_start for range_start, range_end in ranges)


def _validate_seconds(name: str, value: float, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        qualifier = "非负数" if allow_zero else "正数"
        raise DatasetBuildError(f"{name} 必须是{qualifier}")
    minimum_ok = value >= 0 if allow_zero else value > 0
    if not minimum_ok:
        qualifier = "非负数" if allow_zero else "正数"
        raise DatasetBuildError(f"{name} 必须是{qualifier}")
