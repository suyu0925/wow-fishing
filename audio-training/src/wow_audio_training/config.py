from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class TrainingConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SplitRatios:
    train: float
    validation: float
    test: float

    def as_dict(self) -> dict[str, float]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


@dataclass(frozen=True)
class ExcludedSession:
    session_id: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"session_id": self.session_id, "reason": self.reason}


@dataclass(frozen=True)
class TrainingConfig:
    source_path: Path
    dataset_dir: Path
    sessions_dir: Path
    output_dir: Path
    seed: int
    split: SplitRatios
    excluded_sessions: tuple[ExcludedSession, ...]

    @property
    def excluded_ids(self) -> frozenset[str]:
        return frozenset(item.session_id for item in self.excluded_sessions)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "dataset_dir": str(self.dataset_dir),
            "sessions_dir": str(self.sessions_dir),
            "output_dir": str(self.output_dir),
            "seed": self.seed,
            "split": self.split.as_dict(),
            "excluded_sessions": [item.as_dict() for item in self.excluded_sessions],
        }


def load_config(path: Path) -> TrainingConfig:
    path = path.resolve()
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except OSError as exc:
        raise TrainingConfigError(f"无法读取配置文件 {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TrainingConfigError(f"配置文件不是有效 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise TrainingConfigError("配置文件根节点必须是 JSON 对象")

    allowed = {
        "schema_version",
        "dataset_dir",
        "sessions_dir",
        "output_dir",
        "seed",
        "split",
        "excluded_sessions",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise TrainingConfigError(f"配置文件包含未知字段: {', '.join(unknown)}")
    if value.get("schema_version") != 1:
        raise TrainingConfigError("schema_version 必须为 1")

    base = path.parent
    dataset_dir = _directory(value.get("dataset_dir"), "dataset_dir", base)
    sessions_dir = _directory(value.get("sessions_dir"), "sessions_dir", base)
    output_dir = _path(value.get("output_dir"), "output_dir", base)
    if dataset_dir == sessions_dir or sessions_dir in dataset_dir.parents:
        raise TrainingConfigError("dataset_dir 不能位于原始 sessions_dir 内")
    if output_dir == sessions_dir or sessions_dir in output_dir.parents:
        raise TrainingConfigError("output_dir 不能位于原始 sessions_dir 内")
    seed = value.get("seed", 20260801)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise TrainingConfigError("seed 必须是非负整数")
    ratios = _split_ratios(value.get("split"))
    exclusions = _excluded_sessions(value.get("excluded_sessions", []), sessions_dir)
    return TrainingConfig(
        source_path=path,
        dataset_dir=dataset_dir,
        sessions_dir=sessions_dir,
        output_dir=output_dir,
        seed=seed,
        split=ratios,
        excluded_sessions=exclusions,
    )


def _path(value: Any, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise TrainingConfigError(f"{name} 必须是非空路径字符串")
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _directory(value: Any, name: str, base: Path) -> Path:
    path = _path(value, name, base)
    if not path.is_dir():
        raise TrainingConfigError(f"{name} 目录不存在: {path}")
    return path


def _split_ratios(value: Any) -> SplitRatios:
    if not isinstance(value, dict):
        raise TrainingConfigError("split 必须是 JSON 对象")
    allowed = {"train", "validation", "test"}
    unknown = sorted(set(value) - allowed)
    missing = sorted(allowed - set(value))
    if unknown:
        raise TrainingConfigError(f"split 包含未知字段: {', '.join(unknown)}")
    if missing:
        raise TrainingConfigError(f"split 缺少字段: {', '.join(missing)}")
    ratios: dict[str, float] = {}
    for name in sorted(allowed):
        item = value[name]
        if isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0:
            raise TrainingConfigError(f"split.{name} 必须是正数")
        ratios[name] = float(item)
    if not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-9):
        raise TrainingConfigError("split 比例之和必须为 1")
    return SplitRatios(**ratios)


def _excluded_sessions(value: Any, sessions_dir: Path) -> tuple[ExcludedSession, ...]:
    if not isinstance(value, list):
        raise TrainingConfigError("excluded_sessions 必须是数组")
    result: list[ExcludedSession] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) != {"session_id", "reason"}:
            raise TrainingConfigError(
                f"excluded_sessions[{index}] 必须只包含 session_id 和 reason"
            )
        session_id = item["session_id"]
        reason = item["reason"]
        if not isinstance(session_id, str) or not session_id.strip():
            raise TrainingConfigError(f"excluded_sessions[{index}].session_id 无效")
        if Path(session_id).name != session_id or session_id != session_id.strip():
            raise TrainingConfigError(f"excluded_sessions[{index}].session_id 无效")
        if not isinstance(reason, str) or not reason.strip():
            raise TrainingConfigError(f"excluded_sessions[{index}].reason 无效")
        if session_id in seen:
            raise TrainingConfigError(f"重复排除会话: {session_id}")
        if not (sessions_dir / session_id).is_dir():
            raise TrainingConfigError(f"排除的会话不存在: {session_id}")
        seen.add(session_id)
        result.append(ExcludedSession(session_id, reason))
    return tuple(result)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise TrainingConfigError(f"配置文件包含重复字段: {name}")
        result[name] = value
    return result


def _reject_json_constant(value: str) -> Any:
    raise TrainingConfigError(f"配置文件包含非标准 JSON 数值: {value}")
