from __future__ import annotations

import csv
import hashlib
import json
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import TrainingConfig


MANIFEST_FIELDS = (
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
)
LABEL_TARGETS = {"positive": 1, "hard_negative": 0, "verified_negative": 0}


@dataclass(frozen=True)
class ManifestRow:
    clip_path: Path
    relative_clip_path: str
    label: str
    binary_target: int
    session_id: str
    event_id: str
    source: str
    requested_start_sample: int
    requested_end_sample: int
    actual_start_sample: int
    actual_end_sample: int
    padded_left_frames: int
    padded_right_frames: int
    sample_rate: int


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    path: Path
    mode: str
    note: str
    duration_s: float
    frames: int
    sample_rate: int
    audio_files: tuple[Path, ...]
    positive_samples: tuple[int, ...]
    event_labels: dict[str, str]
    dropped_frames: int


@dataclass(frozen=True)
class AuditIssue:
    severity: str
    code: str
    message: str
    session_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.session_id is not None:
            result["session_id"] = self.session_id
        return result


@dataclass
class AuditReport:
    dataset_hash: str
    sessions: dict[str, SessionInfo]
    session_hashes: dict[str, str]
    rows: list[ManifestRow]
    issues: list[AuditIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[AuditIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[AuditIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def counts(self) -> dict[str, int]:
        return dict(Counter(row.label for row in self.rows))

    def rows_for_sessions(self, session_ids: Iterable[str]) -> list[ManifestRow]:
        allowed = set(session_ids)
        return [row for row in self.rows if row.session_id in allowed]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "dataset_hash": self.dataset_hash,
            "session_hashes": dict(sorted(self.session_hashes.items())),
            "counts": self.counts,
            "session_count": len(self.sessions),
            "row_count": len(self.rows),
            "sessions": {
                session_id: {
                    "mode": info.mode,
                    "note": info.note,
                    "duration_s": info.duration_s,
                    "frames": info.frames,
                    "sample_rate": info.sample_rate,
                    "dropped_frames": info.dropped_frames,
                    "positive_count": len(info.positive_samples),
                }
                for session_id, info in sorted(self.sessions.items())
            },
            "issues": [issue.as_dict() for issue in self.issues],
        }


def audit_dataset(config: TrainingConfig) -> AuditReport:
    issues: list[AuditIssue] = []
    sessions: dict[str, SessionInfo] = {}
    session_hashes: dict[str, str] = {}
    rows: list[ManifestRow] = []
    clip_hash_owners: dict[str, str] = {}

    session_dirs = sorted(path for path in config.sessions_dir.iterdir() if path.is_dir())
    for session_dir in session_dirs:
        session_id = session_dir.name
        if session_id in config.excluded_ids:
            issues.append(
                AuditIssue("warning", "session_excluded", "会话已按配置排除", session_id)
            )
            continue
        try:
            metadata = _read_json_object(session_dir / "session.json")
        except ValueError as exc:
            issues.append(AuditIssue("error", "invalid_session", str(exc), session_id))
            continue
        if metadata.get("status") != "completed":
            issues.append(
                AuditIssue(
                    "warning",
                    "session_not_completed",
                    f"忽略 status={metadata.get('status')!r} 的会话",
                    session_id,
                )
            )
            continue
        try:
            session = _load_session(session_dir, metadata)
        except ValueError as exc:
            issues.append(AuditIssue("error", "invalid_session", str(exc), session_id))
            continue
        sessions[session_id] = session
        if not session.note.strip():
            issues.append(
                AuditIssue("warning", "missing_note", "会话没有场景备注", session_id)
            )
        if session.dropped_frames:
            issues.append(
                AuditIssue(
                    "warning",
                    "dropped_audio_frames",
                    f"采集报告丢弃 {session.dropped_frames} 帧",
                    session_id,
                )
            )

        manifest_path = config.dataset_dir / session_id / "manifest.csv"
        if not manifest_path.is_file():
            issues.append(
                AuditIssue(
                    "error", "missing_manifest", f"缺少清单: {manifest_path}", session_id
                )
            )
            continue
        try:
            session_rows = _load_manifest(manifest_path, session)
        except ValueError as exc:
            issues.append(AuditIssue("error", "invalid_manifest", str(exc), session_id))
            continue

        event_labels = session.event_labels
        seen_paths: set[Path] = set()
        manifested_events: set[str] = set()
        valid_rows: list[ManifestRow] = []
        for row in session_rows:
            if row.clip_path in seen_paths:
                issues.append(
                    AuditIssue(
                        "error",
                        "duplicate_clip_path",
                        f"清单重复引用: {row.relative_clip_path}",
                        session_id,
                    )
                )
                continue
            seen_paths.add(row.clip_path)
            if row.source == "hotkey":
                event_label = event_labels.get(row.event_id)
                if event_label is None:
                    issues.append(
                        AuditIssue(
                            "error",
                            "missing_event",
                            f"切片引用不存在或已撤销的事件: {row.event_id}",
                            session_id,
                        )
                    )
                    continue
                if event_label != row.label:
                    issues.append(
                        AuditIssue(
                            "error",
                            "event_label_mismatch",
                            f"切片 {row.event_id} 的标签与事件不一致",
                            session_id,
                        )
                    )
                    continue
                manifested_events.add(row.event_id)
            try:
                _validate_clip(row.clip_path)
            except ValueError as exc:
                issues.append(AuditIssue("error", "invalid_clip", str(exc), session_id))
                continue
            clip_hash = _hash_file(row.clip_path)
            owner = clip_hash_owners.get(clip_hash)
            if owner is not None:
                issues.append(
                    AuditIssue(
                        "warning",
                        "duplicate_audio",
                        f"音频内容与 {owner} 完全相同: {row.relative_clip_path}",
                        session_id,
                    )
                )
            else:
                clip_hash_owners[clip_hash] = f"{session_id}/{row.relative_clip_path}"
            valid_rows.append(row)
        for event_id in sorted(set(event_labels) - manifested_events):
            issues.append(
                AuditIssue(
                    "error",
                    "event_not_in_manifest",
                    f"活动标注没有对应切片: {event_id}",
                    session_id,
                )
            )
        rows.extend(valid_rows)
        session_hashes[session_id] = _hash_session(session, manifest_path, valid_rows)

    known_ids = set(sessions) | config.excluded_ids
    if config.dataset_dir.is_dir():
        dataset_sessions = sorted(
            path for path in config.dataset_dir.iterdir() if path.is_dir()
        )
        for dataset_session in dataset_sessions:
            if dataset_session.name not in known_ids:
                issues.append(
                    AuditIssue(
                        "error",
                        "orphan_dataset",
                        "数据集目录没有对应的已完成原始会话",
                        dataset_session.name,
                    )
                )
    else:
        issues.append(
            AuditIssue("error", "missing_dataset_dir", f"数据集目录不存在: {config.dataset_dir}")
        )

    dataset_hash = _combined_hash(session_hashes)
    return AuditReport(dataset_hash, sessions, session_hashes, rows, issues)


def _load_session(session_dir: Path, metadata: dict[str, Any]) -> SessionInfo:
    session_id = metadata.get("session_id")
    if session_id != session_dir.name:
        raise ValueError(f"session_id 与目录名不一致: {session_id!r}")
    if metadata.get("schema_version") != 1:
        raise ValueError("session.json schema_version 必须为 1")
    mode = metadata.get("mode")
    if mode not in {"fishing", "negative-only"}:
        raise ValueError(f"未知会话模式: {mode!r}")
    note = metadata.get("note", "")
    if not isinstance(note, str):
        raise ValueError("session.json note 必须是字符串")
    audio = metadata.get("audio")
    stats = metadata.get("audio_stats")
    if not isinstance(audio, dict) or not isinstance(stats, dict):
        raise ValueError("session.json 缺少 audio 或 audio_stats")
    sample_rate = audio.get("sample_rate")
    frames = stats.get("frames")
    if (
        sample_rate != 16_000
        or audio.get("channels") != 1
        or audio.get("sample_width_bytes") != 2
        or stats.get("sample_rate") != 16_000
        or isinstance(frames, bool)
        or not isinstance(frames, int)
        or frames <= 0
    ):
        raise ValueError("会话必须包含有效的 16 kHz 音频统计")
    audio_files = tuple(sorted((session_dir / "audio").glob("audio_*.wav")))
    if not audio_files:
        raise ValueError("会话没有 WAV 分段")
    wave_frames = [_wave_frames(path, expected_frames=None) for path in audio_files]
    actual_frames = sum(wave_frames)
    if actual_frames != frames:
        raise ValueError(f"WAV 总帧数 {actual_frames} 与 session.json {frames} 不一致")
    chunks = stats.get("chunks")
    if not isinstance(chunks, list) or len(chunks) != len(audio_files):
        raise ValueError("audio_stats.chunks 与 WAV 分段数量不一致")
    next_start = 0
    for index, (chunk, path, chunk_frames) in enumerate(
        zip(chunks, audio_files, wave_frames, strict=True), start=1
    ):
        if not isinstance(chunk, dict) or chunk != {
            "file": path.name,
            "start_sample": next_start,
            "frames": chunk_frames,
        }:
            raise ValueError(f"audio_stats.chunks 第 {index} 项与 WAV 时间线不一致")
        next_start += chunk_frames
    dropped_frames = stats.get("dropped_frames", 0)
    if (
        isinstance(dropped_frames, bool)
        or not isinstance(dropped_frames, int)
        or dropped_frames < 0
    ):
        raise ValueError("audio_stats.dropped_frames 无效")
    labels = _active_labels(session_dir / "events.jsonl", frames)
    positives = tuple(
        int(event["sample"])
        for event in labels
        if event.get("label") == "positive" and isinstance(event.get("sample"), int)
    )
    return SessionInfo(
        session_id=session_id,
        path=session_dir,
        mode=mode,
        note=note,
        duration_s=frames / sample_rate,
        frames=frames,
        sample_rate=sample_rate,
        audio_files=audio_files,
        positive_samples=positives,
        event_labels={str(event["event_id"]): str(event["label"]) for event in labels},
        dropped_frames=dropped_frames,
    )


def _load_manifest(path: Path, session: SessionInfo) -> list[ManifestRow]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(MANIFEST_FIELDS):
                raise ValueError(f"manifest 字段不符合契约: {reader.fieldnames}")
            values = list(reader)
    except OSError as exc:
        raise ValueError(f"无法读取 {path}: {exc}") from exc
    rows: list[ManifestRow] = []
    dataset_session_dir = path.parent.resolve()
    for line_number, value in enumerate(values, start=2):
        label = value["label"]
        if label not in LABEL_TARGETS:
            raise ValueError(f"manifest 第 {line_number} 行标签无效: {label!r}")
        target = _integer(value["binary_target"], "binary_target", line_number)
        if target != LABEL_TARGETS[label]:
            raise ValueError(f"manifest 第 {line_number} 行标签与 binary_target 不一致")
        if value["session_id"] != session.session_id:
            raise ValueError(f"manifest 第 {line_number} 行 session_id 不一致")
        source = value["source"]
        expected_source = "negative-only" if label == "verified_negative" else "hotkey"
        if source != expected_source:
            raise ValueError(f"manifest 第 {line_number} 行 source 无效: {source!r}")
        relative = value["clip_path"]
        clip_path = (dataset_session_dir / relative).resolve()
        if dataset_session_dir not in clip_path.parents:
            raise ValueError(f"manifest 第 {line_number} 行 clip_path 越界")
        numbers = {
            name: _integer(value[name], name, line_number)
            for name in MANIFEST_FIELDS[6:]
        }
        if numbers["sample_rate"] != 16_000:
            raise ValueError(f"manifest 第 {line_number} 行 sample_rate 必须为 16000")
        if numbers["requested_end_sample"] - numbers["requested_start_sample"] != 32_000:
            raise ValueError(f"manifest 第 {line_number} 行窗口必须为 2 秒")
        if not value["event_id"]:
            raise ValueError(f"manifest 第 {line_number} 行 event_id 为空")
        actual_start = numbers["actual_start_sample"]
        actual_end = numbers["actual_end_sample"]
        requested_start = numbers["requested_start_sample"]
        requested_end = numbers["requested_end_sample"]
        padded_left = numbers["padded_left_frames"]
        padded_right = numbers["padded_right_frames"]
        if not (0 <= actual_start <= actual_end <= session.frames):
            raise ValueError(f"manifest 第 {line_number} 行实际采样范围无效")
        if actual_start - requested_start != padded_left:
            raise ValueError(f"manifest 第 {line_number} 行左侧补齐帧数不一致")
        if requested_end - actual_end != padded_right:
            raise ValueError(f"manifest 第 {line_number} 行右侧补齐帧数不一致")
        if actual_end - actual_start + padded_left + padded_right != 32_000:
            raise ValueError(f"manifest 第 {line_number} 行切片帧数关系不一致")
        rows.append(
            ManifestRow(
                clip_path=clip_path,
                relative_clip_path=relative,
                label=label,
                binary_target=target,
                session_id=session.session_id,
                event_id=value["event_id"],
                source=source,
                **numbers,
            )
        )
    return rows


def _validate_clip(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"切片不存在: {path}")
    _wave_frames(path, expected_frames=32_000)


def _wave_frames(path: Path, expected_frames: int | None) -> int:
    try:
        with wave.open(str(path), "rb") as reader:
            if (
                reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or reader.getframerate() != 16_000
            ):
                raise ValueError(f"WAV 必须是 16 kHz 单声道 16-bit PCM: {path}")
            frames = reader.getnframes()
    except (OSError, wave.Error) as exc:
        raise ValueError(f"无法读取 WAV {path}: {exc}") from exc
    if expected_frames is not None and frames != expected_frames:
        raise ValueError(f"WAV 必须包含 {expected_frames} 帧: {path}")
    return frames


def _active_labels(path: Path, total_frames: int) -> list[dict[str, Any]]:
    active: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    all_ids: set[str] = set()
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
        if not isinstance(event, dict) or event.get("schema_version") != 1:
            raise ValueError(f"事件文件第 {line_number} 行 schema_version 无效")
        kind = event.get("kind")
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ValueError(f"事件文件第 {line_number} 行缺少 event_id")
        if event_id in all_ids:
            raise ValueError(f"事件文件第 {line_number} 行 event_id 重复")
        all_ids.add(event_id)
        sample = event.get("sample")
        if (
            isinstance(sample, bool)
            or not isinstance(sample, int)
            or not 0 <= sample <= total_frames
        ):
            raise ValueError(f"事件文件第 {line_number} 行 sample 无效")
        if kind == "label":
            if event.get("label") not in {"positive", "hard_negative"}:
                raise ValueError(f"事件文件第 {line_number} 行 label 无效")
            if event.get("source") != "hotkey":
                raise ValueError(f"事件文件第 {line_number} 行 source 无效")
            active[event_id] = event
            order.append(event_id)
        elif kind == "undo":
            target = event.get("target_event_id")
            if not isinstance(target, str) or target not in active:
                raise ValueError(f"事件文件第 {line_number} 行撤销目标无效")
            active.pop(target)
        elif kind != "control":
            raise ValueError(f"事件文件第 {line_number} 行 kind 无效")
    return [active[event_id] for event_id in order if event_id in active]


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"无法读取 {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} 不是有效 JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} 根节点必须是对象")
    return value


def _integer(value: str, name: str, line_number: int) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"manifest 第 {line_number} 行 {name} 不是整数") from exc
    if result < 0 and name not in {"requested_start_sample"}:
        raise ValueError(f"manifest 第 {line_number} 行 {name} 不能为负数")
    return result


def _hash_session(
    session: SessionInfo, manifest_path: Path, rows: list[ManifestRow]
) -> str:
    digest = hashlib.sha256()
    entries = [
        ("raw/session.json", session.path / "session.json"),
        ("raw/events.jsonl", session.path / "events.jsonl"),
    ]
    entries.extend((f"raw/audio/{path.name}", path) for path in session.audio_files)
    entries.append(("dataset/manifest.csv", manifest_path))
    entries.extend(
        (f"dataset/{row.relative_clip_path}", row.clip_path) for row in rows
    )
    for name, path in sorted(entries):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_hash_file(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    _update_file_hash(digest, path)
    return digest.hexdigest()


def _update_file_hash(digest: Any, path: Path) -> None:
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)


def _combined_hash(session_hashes: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for session_id, value in sorted(session_hashes.items()):
        digest.update(session_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()
