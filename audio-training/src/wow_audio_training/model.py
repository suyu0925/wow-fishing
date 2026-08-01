from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_SIZE, feature_contract, extract_window_features


class ModelContractError(ValueError):
    pass


class NumpyBiteModel:
    def __init__(
        self,
        metadata: dict[str, Any],
        mean: np.ndarray,
        scale: np.ndarray,
        coefficients: np.ndarray,
        intercept: float,
    ) -> None:
        self.metadata = metadata
        self.mean = mean
        self.scale = scale
        self.coefficients = coefficients
        self.intercept = intercept
        self.threshold = float(metadata["threshold"])
        self.development_only = bool(metadata["development_only"])

    @classmethod
    def load(cls, model_dir: Path | str) -> "NumpyBiteModel":
        directory = Path(model_dir).resolve()
        metadata_path = directory / "model.json"
        weights_path = directory / "weights.npz"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ModelContractError(f"无法读取 {metadata_path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ModelContractError(f"{metadata_path} 不是有效 JSON") from exc
        if not isinstance(metadata, dict):
            raise ModelContractError("model.json 根节点必须是对象")
        _validate_metadata(metadata)
        if _sha256(weights_path) != metadata.get("weights_sha256"):
            raise ModelContractError("weights.npz 的 SHA-256 与模型契约不一致")
        try:
            with np.load(weights_path, allow_pickle=False) as values:
                if set(values.files) != {"mean", "scale", "coefficients", "intercept"}:
                    raise ModelContractError("weights.npz 数组集合不符合模型契约")
                mean = np.asarray(values["mean"], dtype=np.float64)
                scale = np.asarray(values["scale"], dtype=np.float64)
                coefficients = np.asarray(values["coefficients"], dtype=np.float64)
                intercept_values = np.asarray(values["intercept"], dtype=np.float64)
        except (OSError, ValueError) as exc:
            raise ModelContractError(f"无法读取 weights.npz: {exc}") from exc
        if mean.shape != (FEATURE_SIZE,) or scale.shape != (FEATURE_SIZE,):
            raise ModelContractError("标准化参数维度错误")
        if coefficients.shape != (FEATURE_SIZE,) or intercept_values.shape != (1,):
            raise ModelContractError("逻辑回归参数维度错误")
        if not all(np.all(np.isfinite(value)) for value in (mean, scale, coefficients)):
            raise ModelContractError("模型权重包含非有限数值")
        if np.any(scale <= 0) or not np.isfinite(intercept_values[0]):
            raise ModelContractError("模型缩放或截距无效")
        return cls(metadata, mean, scale, coefficients, float(intercept_values[0]))

    def score_features(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.shape[-1:] != (FEATURE_SIZE,):
            raise ValueError(f"特征最后一维必须为 {FEATURE_SIZE}")
        logits = ((values - self.mean) / self.scale) @ self.coefficients + self.intercept
        return _sigmoid(logits)

    def score_window(self, int16_pcm: np.ndarray) -> float:
        return float(self.score_features(extract_window_features(int16_pcm)))


def write_model(
    model_dir: Path,
    *,
    model_id: str,
    mean: np.ndarray,
    scale: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    threshold: float,
    dataset_hash: str,
    metrics: dict[str, Any],
    development_only: bool,
) -> dict[str, Any]:
    model_dir.mkdir(parents=True, exist_ok=False)
    weights_path = model_dir / "weights.npz"
    np.savez(
        weights_path,
        mean=np.asarray(mean, dtype=np.float64),
        scale=np.asarray(scale, dtype=np.float64),
        coefficients=np.asarray(coefficients, dtype=np.float64),
        intercept=np.asarray([intercept], dtype=np.float64),
    )
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "model_id": model_id,
        "model_type": "binary_logistic_regression",
        "development_only": development_only,
        "production_ready": False,
        "release_status": (
            "development_only" if development_only else "evaluation_candidate"
        ),
        "input_contract": {
            "encoding": "signed_int16_pcm",
            "sample_rate": 16_000,
            "channels": 1,
            "window_samples": 32_000,
        },
        "feature_contract": feature_contract(),
        "normalization": {
            "type": "standard_score",
            "mean_array": "mean",
            "scale_array": "scale",
            "zero_variance_scale": 1.0,
        },
        "classifier": {
            "coefficient_array": "coefficients",
            "intercept_array": "intercept",
            "positive_class": 1,
        },
        "threshold": float(threshold),
        "dataset_hash": dataset_hash,
        "metrics": metrics,
        "weights_file": "weights.npz",
        "weights_sha256": _sha256(weights_path),
    }
    (model_dir / "model.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def _validate_metadata(metadata: dict[str, Any]) -> None:
    if metadata.get("schema_version") != 1:
        raise ModelContractError("model.json schema_version 必须为 1")
    if metadata.get("model_type") != "binary_logistic_regression":
        raise ModelContractError("不支持的模型类型")
    if metadata.get("input_contract") != {
        "encoding": "signed_int16_pcm",
        "sample_rate": 16_000,
        "channels": 1,
        "window_samples": 32_000,
    }:
        raise ModelContractError("输入契约不匹配")
    if metadata.get("feature_contract") != feature_contract():
        raise ModelContractError("特征契约不匹配当前运行时")
    threshold = metadata.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
    ):
        raise ModelContractError("模型阈值无效")
    if not isinstance(metadata.get("development_only"), bool):
        raise ModelContractError("development_only 必须是布尔值")
    if metadata.get("weights_file") != "weights.npz":
        raise ModelContractError("模型权重文件契约无效")
    dataset_hash = metadata.get("dataset_hash")
    if (
        not isinstance(dataset_hash, str)
        or len(dataset_hash) != 64
        or any(character not in "0123456789abcdef" for character in dataset_hash)
    ):
        raise ModelContractError("模型数据哈希无效")


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    result = np.empty_like(value)
    positive = value >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    negative_exp = np.exp(value[~positive])
    result[~positive] = negative_exp / (1.0 + negative_exp)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as file:
            while block := file.read(1024 * 1024):
                digest.update(block)
    except OSError as exc:
        raise ModelContractError(f"无法读取 {path}: {exc}") from exc
    return digest.hexdigest()
