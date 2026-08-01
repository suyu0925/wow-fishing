from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import TrainingConfig
from .data import AuditReport


class SplitError(RuntimeError):
    pass


SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class SplitPlan:
    path: Path
    dataset_hash: str
    seed: int
    assignments: dict[str, str]
    session_hashes: dict[str, str]
    stats: dict[str, dict[str, float | int]]

    def session_ids(self, split: str) -> set[str]:
        return {
            session_id
            for session_id, assigned in self.assignments.items()
            if assigned == split
        }

    def as_dict(self, ratios: dict[str, float]) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "dataset_hash": self.dataset_hash,
            "seed": self.seed,
            "ratios": ratios,
            "assignments": dict(sorted(self.assignments.items())),
            "session_hashes": dict(sorted(self.session_hashes.items())),
            "stats": self.stats,
        }


def create_split(config: TrainingConfig, report: AuditReport, name: str) -> SplitPlan:
    if report.errors:
        raise SplitError("数据审计存在错误，不能创建划分")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
        raise SplitError("划分名称只能包含字母、数字、点、下划线和连字符")
    path = config.output_dir / "splits" / f"{name}.json"
    if path.exists():
        raise SplitError(f"划分文件已存在，不会覆盖: {path}")

    positive_sessions = [
        info.session_id
        for info in report.sessions.values()
        if info.mode == "fishing" and info.positive_samples
    ]
    negative_sessions = [
        info.session_id for info in report.sessions.values() if info.mode == "negative-only"
    ]
    if len(positive_sessions) < 3 or len(negative_sessions) < 3:
        raise SplitError(
            "正式划分至少需要 3 个含正样本的 fishing 会话和 3 个 "
            f"negative-only 会话；当前分别为 {len(positive_sessions)} 和 "
            f"{len(negative_sessions)}"
        )

    ratios = config.split.as_dict()
    rng = random.Random(config.seed)
    session_ids = sorted(report.sessions)
    best: tuple[float, tuple[tuple[str, str], ...], dict[str, str]] | None = None
    for _ in range(10_000):
        assignments: dict[str, str] = {}
        for session_id in session_ids:
            value = rng.random()
            if value < ratios["train"]:
                split = "train"
            elif value < ratios["train"] + ratios["validation"]:
                split = "validation"
            else:
                split = "test"
            assignments[session_id] = split
        if not _has_required_coverage(assignments, report):
            continue
        score = _assignment_score(assignments, report, ratios)
        stable = tuple(sorted(assignments.items()))
        candidate = (score, stable, assignments)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise SplitError("在 10000 个确定性候选中找不到满足类别覆盖的会话划分")

    assignments = best[2]
    session_hashes = {
        session_id: report.session_hashes[session_id] for session_id in assignments
    }
    dataset_hash = _split_dataset_hash(session_hashes)
    plan = SplitPlan(
        path=path,
        dataset_hash=dataset_hash,
        seed=config.seed,
        assignments=assignments,
        session_hashes=session_hashes,
        stats=_split_stats(assignments, report),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, plan.as_dict(ratios))
    return plan


def load_split(path: Path, report: AuditReport) -> SplitPlan:
    path = path.resolve()
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except OSError as exc:
        raise SplitError(f"无法读取划分文件 {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SplitError(f"划分文件不是有效 JSON: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise SplitError("划分文件 schema_version 必须为 1")
    expected_fields = {
        "schema_version",
        "dataset_hash",
        "seed",
        "ratios",
        "assignments",
        "session_hashes",
        "stats",
    }
    if set(value) != expected_fields:
        raise SplitError("划分文件字段集合不符合 schema_version 1 契约")
    seed = value.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SplitError("划分文件 seed 无效")
    ratios = value.get("ratios")
    if (
        not isinstance(ratios, dict)
        or set(ratios) != set(SPLIT_NAMES)
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            or item <= 0
            for item in ratios.values()
        )
        or not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-9)
    ):
        raise SplitError("划分文件 ratios 无效")
    if not isinstance(value.get("stats"), dict):
        raise SplitError("划分文件 stats 无效")
    assignments = value.get("assignments")
    hashes = value.get("session_hashes")
    if not isinstance(assignments, dict) or not isinstance(hashes, dict):
        raise SplitError("划分文件缺少 assignments 或 session_hashes")
    if set(assignments) != set(hashes):
        raise SplitError("划分文件 assignments 与 session_hashes 不一致")
    parsed: dict[str, str] = {}
    parsed_hashes: dict[str, str] = {}
    for session_id, split in assignments.items():
        if not isinstance(session_id, str) or split not in SPLIT_NAMES:
            raise SplitError("划分文件包含无效 assignment")
        expected_hash = hashes.get(session_id)
        actual_hash = report.session_hashes.get(session_id)
        if not isinstance(expected_hash, str) or actual_hash != expected_hash:
            raise SplitError(f"会话内容与划分快照不一致: {session_id}")
        parsed[session_id] = split
        parsed_hashes[session_id] = expected_hash
    if not parsed or not _has_required_coverage(parsed, report):
        raise SplitError("划分文件不满足各分组正负会话覆盖要求")
    dataset_hash = _split_dataset_hash(parsed_hashes)
    if value.get("dataset_hash") != dataset_hash:
        raise SplitError("划分文件 dataset_hash 不匹配")
    return SplitPlan(
        path=path,
        dataset_hash=dataset_hash,
        seed=seed,
        assignments=parsed,
        session_hashes=parsed_hashes,
        stats=_split_stats(parsed, report),
    )


def _has_required_coverage(assignments: dict[str, str], report: AuditReport) -> bool:
    for split in SPLIT_NAMES:
        infos = [
            report.sessions[session_id]
            for session_id, assigned in assignments.items()
            if assigned == split
        ]
        if not any(info.mode == "fishing" and info.positive_samples for info in infos):
            return False
        if not any(info.mode == "negative-only" for info in infos):
            return False
    return True


def _assignment_score(
    assignments: dict[str, str], report: AuditReport, ratios: dict[str, float]
) -> float:
    stats = _split_stats(assignments, report)
    total_positive = sum(float(item["positive_count"]) for item in stats.values()) or 1.0
    total_negative = sum(float(item["negative_duration_s"]) for item in stats.values()) or 1.0
    total_duration = sum(float(item["duration_s"]) for item in stats.values()) or 1.0
    score = 0.0
    for split in SPLIT_NAMES:
        target = ratios[split]
        score += (float(stats[split]["positive_count"]) / total_positive - target) ** 2
        score += (float(stats[split]["negative_duration_s"]) / total_negative - target) ** 2
        score += (float(stats[split]["duration_s"]) / total_duration - target) ** 2
    return score


def _split_stats(
    assignments: dict[str, str], report: AuditReport
) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for split in SPLIT_NAMES:
        session_ids = {
            session_id
            for session_id, assigned in assignments.items()
            if assigned == split
        }
        infos = [report.sessions[session_id] for session_id in session_ids]
        rows = report.rows_for_sessions(session_ids)
        result[split] = {
            "session_count": len(infos),
            "positive_count": sum(row.binary_target for row in rows),
            "negative_count": sum(1 for row in rows if row.binary_target == 0),
            "duration_s": round(sum(info.duration_s for info in infos), 6),
            "negative_duration_s": round(
                sum(info.duration_s for info in infos if info.mode == "negative-only"), 6
            ),
        }
    return result


def _split_dataset_hash(session_hashes: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for session_id, value in sorted(session_hashes.items()):
        digest.update(session_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise SplitError(f"划分文件包含重复字段: {name}")
        result[name] = value
    return result


def _reject_json_constant(value: str) -> Any:
    raise SplitError(f"划分文件包含非标准 JSON 数值: {value}")
