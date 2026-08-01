from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import TrainingConfig
from .data import AuditReport, ManifestRow, audit_dataset
from .features import (
    extract_sliding_features,
    extract_window_features,
    feature_contract,
    read_pcm16_wav,
    read_session_pcm,
)
from .model import NumpyBiteModel, write_model
from .splitting import SplitPlan, load_split


class TrainingError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    model_dir: Path
    model_id: str
    threshold: float
    development_only: bool
    metrics: dict[str, Any]


def run_training(
    config: TrainingConfig,
    *,
    split_path: Path | None = None,
    development: bool = False,
) -> RunResult:
    if development == (split_path is not None):
        raise TrainingError("必须且只能选择正式划分或 development 模式")
    code_state = _code_state()
    report = audit_dataset(config)
    if report.errors:
        details = "；".join(issue.message for issue in report.errors[:5])
        raise TrainingError(f"数据审计存在错误，不能训练: {details}")
    if development:
        assignments = {session_id: "development" for session_id in report.sessions}
        plan = None
        selected_hash = report.dataset_hash
    else:
        assert split_path is not None
        plan = load_split(split_path, report)
        assignments = plan.assignments
        selected_hash = plan.dataset_hash

    rows_by_group = _rows_by_group(report, assignments, development)
    train_rows = rows_by_group["train"]
    train_features, train_targets, train_sessions = _load_rows(train_rows)
    _require_two_classes(train_targets, "训练集")
    mean = train_features.mean(axis=0)
    scale = train_features.std(axis=0)
    scale[scale == 0.0] = 1.0
    normalized_train = (train_features - mean) / scale
    weights = _sample_weights(train_targets, train_sessions)

    LogisticRegression, roc_auc_score, average_precision_score = _sklearn()
    classifier = LogisticRegression(
        solver="liblinear",
        C=1.0,
        max_iter=1000,
        random_state=config.seed,
    )
    classifier.fit(normalized_train, train_targets, sample_weight=weights)
    coefficients = np.asarray(classifier.coef_[0], dtype=np.float64)
    intercept = float(classifier.intercept_[0])

    probabilities: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    prediction_rows: list[dict[str, Any]] = []
    for group, rows in rows_by_group.items():
        features, labels, _ = _load_rows(rows)
        probs = _logistic_probabilities(
            (features - mean) / scale, coefficients, intercept
        )
        probabilities[group] = probs
        targets[group] = labels
        for row, probability in zip(rows, probs, strict=True):
            prediction_rows.append(
                {
                    "group": group,
                    "session_id": row.session_id,
                    "clip_path": str(row.clip_path),
                    "label": row.label,
                    "binary_target": row.binary_target,
                    "probability": format(float(probability), ".17g"),
                }
            )

    calibration_group = "train" if development else "validation"
    threshold = _zero_false_positive_threshold(
        targets[calibration_group], probabilities[calibration_group], calibration_group
    )
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "development_only": development,
        "independent_test_evaluation": not development,
        "threshold_source": (
            "all_training_data_zero_false_positives"
            if development
            else "validation_zero_false_positives"
        ),
        "threshold": threshold,
        "groups": {},
    }
    for group in rows_by_group:
        metrics["groups"][group] = _metrics(
            targets[group],
            probabilities[group],
            threshold,
            roc_auc_score,
            average_precision_score,
        )
        metrics["groups"][group]["independent_evaluation"] = (
            not development and group == "test"
        )
    if not development and metrics["groups"]["validation"]["recall"] == 0.0:
        raise TrainingError("验证集在零误报阈值下召回率为 0，拒绝正式导出")

    model_id = _model_id(
        selected_hash, coefficients, intercept, threshold, development, config.seed
    )
    run_dir = _new_run_dir(config.output_dir, model_id)
    _write_json(run_dir / "effective_config.json", config.as_dict())
    _write_json(run_dir / "audit.json", report.as_dict())
    if plan is not None:
        shutil.copyfile(plan.path, run_dir / "split.json")
    else:
        _write_json(
            run_dir / "split.json",
            {
                "schema_version": 1,
                "development_only": True,
                "dataset_hash": report.dataset_hash,
                "assignments": assignments,
                "warning": "使用全部有效数据，不是独立评估划分",
            },
        )
    _write_json(run_dir / "metrics.json", metrics)
    _write_predictions(run_dir / "predictions.csv", prediction_rows)
    _write_json(run_dir / "code_state.json", code_state)

    model_dir = run_dir / "model"
    write_model(
        model_dir,
        model_id=model_id,
        mean=mean,
        scale=scale,
        coefficients=coefficients,
        intercept=intercept,
        threshold=threshold,
        dataset_hash=selected_hash,
        metrics=metrics,
        development_only=development,
    )
    runtime_model = NumpyBiteModel.load(model_dir)
    exported = runtime_model.score_features(train_features)
    expected = classifier.predict_proba(normalized_train)[:, 1]
    if not np.allclose(exported, expected, rtol=0.0, atol=1e-6):
        raise TrainingError("NumPy 导出模型与 scikit-learn 概率不一致")

    replay = _replay(report, assignments, runtime_model, development)
    _write_json(run_dir / "replay_metrics.json", replay)
    return RunResult(run_dir, model_dir, model_id, threshold, development, metrics)


def score_wav(model_dir: Path, wav_path: Path) -> dict[str, Any]:
    model = NumpyBiteModel.load(model_dir)
    pcm = read_pcm16_wav(wav_path)
    if pcm.size == 32_000:
        probability = model.score_window(pcm)
        return {
            "model_id": model.metadata["model_id"],
            "development_only": model.development_only,
            "threshold": model.threshold,
            "window_count": 1,
            "scores": [
                {
                    "start_s": 0.0,
                    "end_s": 2.0,
                    "probability": probability,
                    "above_threshold": probability >= model.threshold,
                }
            ],
        }
    starts, features = extract_sliding_features(pcm)
    probabilities = model.score_features(features)
    return {
        "model_id": model.metadata["model_id"],
        "development_only": model.development_only,
        "threshold": model.threshold,
        "window_count": int(starts.size),
        "scores": [
            {
                "start_s": float(start / 16_000),
                "end_s": float((start + 32_000) / 16_000),
                "probability": float(probability),
                "above_threshold": bool(probability >= model.threshold),
            }
            for start, probability in zip(starts, probabilities, strict=True)
        ],
    }


def _rows_by_group(
    report: AuditReport, assignments: dict[str, str], development: bool
) -> dict[str, list[ManifestRow]]:
    if development:
        rows = report.rows_for_sessions(assignments)
        if not rows:
            raise TrainingError("没有可用于开发训练的样本")
        return {"train": rows}
    result = {
        group: report.rows_for_sessions(
            session_id for session_id, assigned in assignments.items() if assigned == group
        )
        for group in ("train", "validation", "test")
    }
    for group, rows in result.items():
        if not rows:
            raise TrainingError(f"{group} 分组没有样本")
        _require_two_classes(
            np.asarray([row.binary_target for row in rows], dtype=np.int64), group
        )
    return result


def _load_rows(
    rows: list[ManifestRow],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.stack(
        [extract_window_features(read_pcm16_wav(row.clip_path)) for row in rows]
    )
    targets = np.asarray([row.binary_target for row in rows], dtype=np.int64)
    sessions = np.asarray([row.session_id for row in rows])
    return features, targets, sessions


def _sample_weights(targets: np.ndarray, sessions: np.ndarray) -> np.ndarray:
    weights = np.empty(targets.size, dtype=np.float64)
    for session_id in np.unique(sessions):
        mask = sessions == session_id
        weights[mask] = 1.0 / np.count_nonzero(mask)
    for target in (0, 1):
        mask = targets == target
        total = weights[mask].sum()
        if total <= 0:
            raise TrainingError("训练集必须同时包含正负样本")
        weights[mask] *= 0.5 / total
    weights *= targets.size / weights.sum()
    return weights


def _zero_false_positive_threshold(
    targets: np.ndarray, probabilities: np.ndarray, group: str
) -> float:
    negatives = probabilities[targets == 0]
    if negatives.size == 0:
        raise TrainingError(f"{group} 没有负样本，无法校准零误报阈值")
    return float(np.nextafter(float(negatives.max()), np.inf))


def _logistic_probabilities(
    normalized_features: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
) -> np.ndarray:
    logits = normalized_features @ coefficients + intercept
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    negative_exp = np.exp(logits[~positive])
    result[~positive] = negative_exp / (1.0 + negative_exp)
    return result


def _metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    roc_auc_score: Any,
    average_precision_score: Any,
) -> dict[str, Any]:
    predictions = probabilities >= threshold
    positives = targets == 1
    negatives = ~positives
    tp = int(np.count_nonzero(predictions & positives))
    fp = int(np.count_nonzero(predictions & negatives))
    tn = int(np.count_nonzero(~predictions & negatives))
    fn = int(np.count_nonzero(~predictions & positives))
    return {
        "sample_count": int(targets.size),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "pr_auc": float(average_precision_score(targets, probabilities)),
    }


def _replay(
    report: AuditReport,
    assignments: dict[str, str],
    model: NumpyBiteModel,
    development: bool,
) -> dict[str, Any]:
    sessions: dict[str, Any] = {}
    for session_id in sorted(assignments):
        session = report.sessions[session_id]
        pcm = read_session_pcm(session.audio_files)
        starts, features = extract_sliding_features(pcm)
        probabilities = model.score_features(features)
        crossings = probabilities >= model.threshold
        group = "development" if development else assignments[session_id]
        item: dict[str, Any] = {
            "group": group,
            "mode": session.mode,
            "window_count": int(starts.size),
        }
        if session.mode == "negative-only":
            count = int(np.count_nonzero(crossings))
            item.update(
                {
                    "above_threshold_windows": count,
                    "above_threshold_windows_per_hour": (
                        count / (session.duration_s / 3600.0)
                        if session.duration_s > 0
                        else None
                    ),
                }
            )
        if session.positive_samples:
            end_samples = starts + 32_000
            events = []
            for marker in session.positive_samples:
                nearby = np.flatnonzero(
                    crossings & (end_samples >= marker - 8_000) & (end_samples <= marker + 8_000)
                )
                first = int(nearby[0]) if nearby.size else None
                events.append(
                    {
                        "marker_sample": marker,
                        "detected_within_0_5_s": first is not None,
                        "first_hit_offset_s": (
                            float((end_samples[first] - marker) / 16_000)
                            if first is not None
                            else None
                        ),
                    }
                )
            item["positive_markers"] = events
        sessions[session_id] = item
    return {
        "schema_version": 1,
        "development_only": development,
        "window_seconds": 2.0,
        "hop_seconds": 0.1,
        "detection_time_reference": "window_end",
        "offset_is_physical_detection_latency": False,
        "cooldown_or_debounce_applied": False,
        "sessions": sessions,
    }


def _require_two_classes(targets: np.ndarray, name: str) -> None:
    if set(np.unique(targets).tolist()) != {0, 1}:
        raise TrainingError(f"{name}必须同时包含正负样本")


def _sklearn() -> tuple[Any, Any, Any]:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError as exc:
        raise TrainingError(
            "训练需要 scikit-learn；请先安装 audio-training 包的依赖"
        ) from exc
    return LogisticRegression, roc_auc_score, average_precision_score


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _model_id(
    dataset_hash: str,
    coefficients: np.ndarray,
    intercept: float,
    threshold: float,
    development: bool,
    seed: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(dataset_hash.encode("ascii"))
    digest.update(
        json.dumps(feature_contract(), sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    )
    digest.update(coefficients.astype("<f8").tobytes())
    digest.update(np.asarray([intercept, threshold], dtype="<f8").tobytes())
    digest.update(f"{development}:{seed}".encode("ascii"))
    return f"audio-bite-lr-{digest.hexdigest()[:12]}"


def _new_run_dir(output_dir: Path, model_id: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = output_dir / "runs" / f"{stamp}-{model_id}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "group",
                "session_id",
                "clip_path",
                "label",
                "binary_target",
                "probability",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def _code_state() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty_lines = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return {
            "git_revision": revision,
            "dirty": bool(dirty_lines),
            "dirty_paths": dirty_lines,
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"git_revision": None, "dirty": None, "error": str(exc)}
