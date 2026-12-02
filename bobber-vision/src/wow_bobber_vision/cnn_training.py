from __future__ import annotations

import hashlib
import json
import math
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .cnn import MODEL_FORMAT, STRIDE, BobberCNN, locate_cnn
from .review import Review, _point
from .vision import Candidate, Rect, confirmed_landing, detect, search_region


PATCH = 80
SEED = 73
HIT_RADIUS_AT_1080P = 8


@dataclass(frozen=True)
class Label:
    session: Path
    stamp: datetime
    actual: tuple[int, int] | None
    predicted: tuple[int, int] | None
    review_id: str
    verdict: str
    image_size: tuple[int, int]


def _read_label(session: Path, latest: Path) -> Label:
    review = Review.load(latest.parent.parent)
    record = json.loads(latest.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema_version") != 1 or record.get("review_id") != latest.stem
            or record.get("screenshot") != review.screenshot.name
            or record.get("image_size") != list(review.image_size)):
        raise ValueError(f"复核记录与截图不匹配：{latest}")
    verdict = record.get("verdict")
    if verdict == "no_bobber" and record.get("actual_point") is None:
        actual = None
    elif verdict in ("correct", "corrected"):
        actual = _point(record.get("actual_point"), review.image_size)
        if verdict == "correct" and actual != review.predicted:
            raise ValueError(f"复核确认点与首选点不匹配：{latest}")
    else:
        raise ValueError(f"无法使用复核结论：{latest}")
    stamp = datetime.strptime(session.name.split("Z-", 1)[0], "%Y%m%dT%H%M%S")
    return Label(session, stamp, actual, review.predicted, latest.stem, verdict, review.image_size)


def _latest_review(session: Path) -> Path | None:
    return max(session.glob("analyses/*/reviews/*.json"), key=lambda path: path.name, default=None)


def _read_labels(root: Path) -> list[Label]:
    labels = []
    for session in sorted(root.iterdir()):
        latest = _latest_review(session)
        if latest is not None:
            labels.append(_read_label(session, latest))
    return labels


def _group_labels(labels: list[Label]) -> list[list[Label]]:
    groups: list[list[Label]] = []
    for label in labels:
        if not groups or (label.stamp - groups[-1][-1].stamp).total_seconds() > 1800:
            groups.append([])
        groups[-1].append(label)
    return groups


def _split(labels: list[Label]) -> tuple[list[Label], list[Label], list[Label]]:
    groups = _group_labels(labels)
    if len(groups) < 4:
        raise ValueError("训练至少需要四组已复核截图，各组间隔超过 30 分钟")
    test = {len(groups) - 1}
    if not any(label.actual is None for label in groups[-1]):
        absent = [index for index, group in enumerate(groups[:-1]) if any(label.actual is None for label in group)]
        if absent:
            test.add(absent[-1])
    validation = next(index for index in reversed(range(len(groups))) if index not in test)
    train, calibrate, held_out = [], [], []
    for index, group in enumerate(groups):
        target = held_out if index in test else calibrate if index == validation else train
        target.extend(group)
    if sum(label.actual is not None for label in train) < 12 or not all(
        any(label.actual is not None for label in split) for split in (calibrate, held_out)
    ):
        raise ValueError("训练至少需要 12 个正标注，校准和测试各至少需要一个")
    return train, calibrate, held_out


def _read_frame(label: Label, name: str) -> np.ndarray:
    with Image.open(label.session / f"{name}.png") as image:
        return np.array(image.convert("RGB"))


def _sample_patches(labels: list[Label]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    grid = np.arange(PATCH // STRIDE, dtype=np.float32) * STRIDE
    images, targets = [], []
    for label in labels:
        after = _read_frame(label, "after_2")
        before = _read_frame(label, "before_2")
        if after.shape != before.shape:
            raise ValueError(f"抛竿前后的截图尺寸不同：{label.session}")
        height, width = after.shape[:2]
        left, top, right, bottom = search_region(width, height, None)
        for sample in range(144):
            positive = label.actual is not None and sample < 96
            frame = after
            if positive:
                center_x, center_y = np.array(label.actual) + rng.uniform(-14, 14, 2)
            elif sample % 3 == 0 and label.predicted is not None and (
                label.actual is None or math.dist(label.actual, label.predicted) > 20
            ):
                center_x, center_y = label.predicted
            else:
                center_x = rng.uniform(left, right)
                center_y = rng.uniform(top, bottom)
                if label.actual is not None and (sample % 2 == 0 or math.dist(label.actual, (center_x, center_y)) < 100):
                    frame = before
            scale = rng.uniform(0.5, 1.8)
            offset_x, offset_y = PATCH / 2 - center_x * scale, PATCH / 2 - center_y * scale
            transform = np.array(((scale, 0, offset_x), (0, scale, offset_y)), dtype=np.float32)
            patch = cv2.warpAffine(frame, transform, (PATCH, PATCH), borderMode=cv2.BORDER_REFLECT_101)
            if rng.random() < 0.5:
                patch = np.clip(patch.astype(np.float32) * rng.uniform(0.58, 1.42) + rng.uniform(-16, 16, 3), 0, 255)
            target = np.zeros((PATCH // STRIDE, PATCH // STRIDE), dtype=np.bool_)
            if positive:
                point_x = label.actual[0] * scale + offset_x
                point_y = label.actual[1] * scale + offset_y
                if rng.random() < 0.4:
                    row = round(point_y) + int(rng.integers(-7, 4))
                    strip = patch[row:row + int(rng.integers(2, 7))]
                    opacity = rng.uniform(0.18, 0.58)
                    strip[:] = strip * (1 - opacity) + patch[row, :16].mean(axis=0) * opacity
                target = (grid[None, :] - point_x) ** 2 + (grid[:, None] - point_y) ** 2 <= 4.5 ** 2
            images.append(patch.astype(np.uint8, copy=False))
            targets.append(target)
    return np.stack(images), np.stack(targets)


def _fit(labels: list[Label], destination: Path, epochs: int) -> None:
    try:
        import onnx  # noqa: F401
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("训练 CNN 需要安装 bobber-vision[training]") from exc

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, targets = _sample_patches(labels)
    images = torch.from_numpy(images).permute(0, 3, 1, 2)
    targets = torch.from_numpy(targets[:, None])
    net = nn.Sequential(
        nn.Conv2d(3, 8, 5, stride=2, padding=2), nn.BatchNorm2d(8), nn.LeakyReLU(0.1),
        nn.Conv2d(8, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16), nn.LeakyReLU(0.1),
        nn.Conv2d(16, 24, 3, padding=1), nn.BatchNorm2d(24), nn.LeakyReLU(0.1),
        nn.Conv2d(24, 24, 3, padding=1), nn.BatchNorm2d(24), nn.LeakyReLU(0.1),
        nn.Conv2d(24, 1, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    positive_weight = torch.tensor([18.0], device=device)
    for epoch in range(epochs):
        epoch_loss = 0.0
        for indices in torch.randperm(len(images)).split(48):
            patch = images[indices].to(device=device, dtype=torch.float32) / 255
            target = targets[indices].to(device=device, dtype=torch.float32)
            logits = net(patch)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
            weight = 1 + target * (positive_weight - 1)
            loss = (weight * bce * (1 - (-bce).exp()).square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        schedule.step()
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"CNN {device}，第 {epoch + 1}/{epochs} 轮，损失 {epoch_loss / math.ceil(len(images) / 48):.5f}", flush=True)
    exported = nn.Sequential(net.cpu().eval(), nn.Sigmoid())
    torch.onnx.export(
        exported, torch.zeros((1, 3, PATCH, PATCH)), str(destination), opset_version=12,
        input_names=["rgb"], output_names=["heatmap"], dynamo=False,
        dynamic_axes={"rgb": {2: "height", 3: "width"}, "heatmap": {2: "rows", 3: "columns"}},
    )


def _evaluate(
    labels: list[Label], model: BobberCNN, templates: tuple[np.ndarray, ...] = (),
) -> list[dict]:
    results = []
    for label in labels:
        before, after = [
            [_read_frame(label, f"{phase}_{index}") for index in (1, 2, 3)]
            for phase in ("before", "after")
        ]
        height, width = after[1].shape[:2]
        roi = search_region(width, height, None)
        radius = max(4, round(height * HIT_RADIUS_AT_1080P / 1080))
        methods = {
            "cnn": lambda: _cnn_result(model, before, after, roi),
        }
        if templates:
            methods["hybrid"] = lambda: _cnn_result(model, before, after, roi, templates)
            methods["template"] = lambda: _template_result(before, after, roi, templates)
        result = {"round": label.session.name, "review": label.review_id, "actual_point": label.actual, "radius": radius}
        for method, evaluate in methods.items():
            start = time.perf_counter()
            preview, accepted = evaluate()
            result[method] = {
                "ms": (time.perf_counter() - start) * 1000,
                "preview": preview.point if preview else None,
                "accepted": accepted.point if accepted else None,
                "score": accepted.score if accepted else None,
            }
        results.append(result)
    return results


def _cnn_result(
    model: BobberCNN, before: list[np.ndarray], after: list[np.ndarray], roi: Rect,
    templates: tuple[np.ndarray, ...] = (),
) -> tuple[Candidate | None, Candidate | None]:
    candidates, _, accepted = locate_cnn(model, before, after, roi, templates)
    return candidates[0] if candidates else None, accepted


def _template_result(
    before: list[np.ndarray], after: list[np.ndarray], roi: Rect, templates: tuple[np.ndarray, ...],
) -> tuple[Candidate | None, Candidate | None]:
    candidates, changed = detect(before, after, roi, templates)
    return candidates[0] if candidates else None, confirmed_landing(before, after, roi, templates, candidates, changed)


def _hit(result: dict, point: tuple[int, int] | None) -> bool:
    actual = result["actual_point"]
    return actual is not None and point is not None and math.dist(actual, point) <= result["radius"]


def _summary(results: list[dict], method: str) -> dict:
    return {
        "present": sum(result["actual_point"] is not None for result in results),
        "absent": sum(result["actual_point"] is None for result in results),
        "preview_hits": sum(_hit(result, result[method]["preview"]) for result in results),
        "correct_locks": sum(_hit(result, result[method]["accepted"]) for result in results),
        "wrong_locks": sum(
            result[method]["accepted"] is not None and not _hit(result, result[method]["accepted"]) for result in results
        ),
        "p50_ms": round(float(np.median([result[method]["ms"] for result in results])), 1),
        "p95_ms": round(float(np.percentile([result[method]["ms"] for result in results], 95)), 1),
    }


def train_cnn(root: Path, output: Path, epochs: int, templates: tuple[np.ndarray, ...]) -> None:
    if epochs < 1:
        raise ValueError("--epochs 必须是正整数")
    train, validation, test = _split(_read_labels(root))
    print(f"训练 {len(train)} 轮，阈值校准 {len(validation)} 轮，独立回放 {len(test)} 轮。", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        weights = staging / "weights.onnx"
        _fit(train, weights, epochs)
        summary = _evaluate_export(staging, weights, train, validation, test, epochs, templates)
        for name in ("weights.onnx", "evaluation.json", "model.json"):
            (staging / name).replace(output / name)
    print(json.dumps(summary, indent=2), flush=True)


def _evaluate_export(
    output: Path, weights: Path, train: list[Label], validation: list[Label], test: list[Label],
    epochs: int, templates: tuple[np.ndarray, ...],
) -> dict:
    config = {"format": MODEL_FORMAT, "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(), "threshold": 0.449}
    metadata = output / "model.json"
    metadata.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    model = BobberCNN(output)
    validation_rows = _evaluate(validation, model, templates)
    methods = ["cnn", "hybrid"] if templates else ["cnn"]
    wrong_scores = [
        result[method]["score"] for result in validation_rows for method in methods
        if result[method]["accepted"] is not None and not _hit(result, result[method]["accepted"])
    ]
    config["threshold"] = min(1.0, max(0.55, max(wrong_scores, default=0.0) + 0.005))
    model.threshold = config["threshold"]
    test_rows = _evaluate(test, model, templates)
    if templates:
        methods.append("template")
    summary = {method: _summary(test_rows, method) for method in methods}
    report = {
        "schema_version": 1, "model": config, "seed": SEED, "epochs": epochs,
        "template_rgb_sha256": [hashlib.sha256(template.tobytes()).hexdigest() for template in templates],
        "train": [{"round": label.session.name, "review": label.review_id} for label in train],
        "calibration_probe_threshold": 0.449,
        "validation": validation_rows, "test": test_rows, "test_summary": summary,
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metadata.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return summary
