from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .vision import Candidate, Rect, _difference_candidates, frame_change


MODEL_FORMAT = "bobber-point-cnn-v1"
STRIDE = 4
SCALES = (1.0, 0.75, 0.55)
PREVIEW_FLOOR = 0.30
MIN_NOVELTY = 0.15
MIN_LEAD = 0.06
MIN_STABILITY = 0.45
MATCH_RADIUS = 12


class BobberCNN:
    def __init__(self, directory: Path) -> None:
        config = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("format") != MODEL_FORMAT:
            raise ValueError("浮标 CNN 模型格式不受支持")
        threshold = config.get("threshold")
        if type(threshold) not in (float, int) or not 0 < threshold <= 1:
            raise ValueError("浮标 CNN 的阈值无效")
        weights = (directory / "weights.onnx").read_bytes()
        digest = hashlib.sha256(weights).hexdigest()
        if config.get("sha256") != digest:
            raise ValueError("浮标 CNN 权重与 model.json 不匹配")
        self.info = {"format": MODEL_FORMAT, "sha256": digest, "threshold": float(threshold)}
        self.threshold = float(threshold)
        self._net = cv2.dnn.readNetFromONNX(np.frombuffer(weights, dtype=np.uint8))
        self._scores(np.zeros((64, 64, 3), dtype=np.uint8))

    def _scores(self, rgb: np.ndarray) -> np.ndarray:
        self._net.setInput(cv2.dnn.blobFromImage(rgb, scalefactor=1 / 255))
        scores = self._net.forward()
        height, width = rgb.shape[:2]
        expected = (1, 1, math.ceil(height / STRIDE), math.ceil(width / STRIDE))
        if scores.shape != expected or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
            raise ValueError("浮标 CNN 必须输出步长为 4 的单通道概率图")
        return scores[0, 0]

    def _scan(self, frame: np.ndarray, roi: Rect, support: np.ndarray | None) -> list[Candidate]:
        left, top, right, bottom = roi
        crop = frame[top:bottom, left:right]
        peaks = []
        for scale in SCALES:
            size = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
            scaled = crop if scale == 1 else cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            scale_x, scale_y = size[0] / crop.shape[1], size[1] / crop.shape[0]
            scores = self._scores(scaled)
            if support is not None:
                scaled_support = support if scale == 1 else cv2.resize(support, size, interpolation=cv2.INTER_AREA)
                scores = scores * (0.55 + 0.45 * scaled_support[::STRIDE, ::STRIDE])
            suppress = max(1, round(MATCH_RADIUS * scale / STRIDE))
            for _ in range(12):
                _, score, _, (column, row) = cv2.minMaxLoc(scores)
                if score < PREVIEW_FLOOR:
                    break
                x = min(right - 1, left + round((column * STRIDE + 0.5) / scale_x - 0.5))
                y = min(bottom - 1, top + round((row * STRIDE + 0.5) / scale_y - 0.5))
                radius = round(10 / scale)
                box = max(left, x - radius), max(top, y - radius), min(right, x + radius + 1), min(bottom, y + radius + 1)
                peaks.append(Candidate("cnn", box, (x, y), score))
                scores[max(0, row - suppress):row + suppress + 1,
                       max(0, column - suppress):column + suppress + 1] = 0
        selected = []
        for candidate in sorted(peaks, key=lambda peak: peak.score, reverse=True):
            if all(math.dist(candidate.point, prior.point) > 2 * MATCH_RADIUS for prior in selected):
                selected.append(candidate)
                if len(selected) == 12:
                    break
        return selected

    def _near_scores(self, frames: list[np.ndarray], point: tuple[int, int], roi: Rect) -> list[float]:
        x, y = point
        left, top = max(roi[0], x - 32), max(roi[1], y - 32)
        right, bottom = min(roi[2], x + 33), min(roi[3], y + 33)
        maxima = [0.0] * len(frames)
        for scale in SCALES:
            size = max(1, round((right - left) * scale)), max(1, round((bottom - top) * scale))
            x_grid = (np.arange(math.ceil(size[0] / STRIDE)) * STRIDE + 0.5) * (right - left) / size[0] - 0.5
            y_grid = (np.arange(math.ceil(size[1] / STRIDE)) * STRIDE + 0.5) * (bottom - top) / size[1] - 0.5
            inside = (x_grid[None, :] + left - x) ** 2 + (y_grid[:, None] + top - y) ** 2 <= MATCH_RADIUS ** 2
            for index, frame in enumerate(frames):
                crop = frame[top:bottom, left:right]
                if scale != 1:
                    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
                score = float(self._scores(crop)[inside].max(initial=0))
                maxima[index] = max(maxima[index], score)
        return maxima

    def locate(
        self, before: list[np.ndarray], after: list[np.ndarray], roi: Rect, support: np.ndarray | None,
    ) -> tuple[list[Candidate], Candidate | None]:
        peaks = self._scan(after[1], roi, support)
        eligible = []
        for candidate in peaks:
            if candidate.score < MIN_STABILITY:
                break
            scores = self._near_scores([*before, after[0], after[2]], candidate.point, roi)
            stable = min(candidate.score, max(scores[3:]))
            if stable >= MIN_STABILITY and max(scores[3:]) - max(scores[:3]) >= MIN_NOVELTY:
                eligible.append(candidate)

        winner = None
        if eligible:
            first = eligible[0]
            peaks.remove(first)
            peaks.insert(0, first)
            if first.score > self.threshold and (len(eligible) == 1 or first.score - eligible[1].score >= MIN_LEAD):
                winner = first
        return peaks[:6], winner


def _refine(
    frame: np.ndarray, candidate: Candidate, templates: tuple[np.ndarray, ...], roi: Rect,
) -> tuple[Candidate, float]:
    center_x, center_y = candidate.point
    best = candidate
    best_match = 0.74
    for index, template in enumerate(templates):
        for scale in (0.75, 1.0, 1.33, 1.66, 2.0):
            height, width = template.shape[:2]
            size = max(3, round(width * scale)), max(3, round(height * scale))
            width, height = size
            left = max(roi[0], center_x - width // 2 - 18)
            top = max(roi[1], center_y - height // 2 - 18)
            right = min(roi[2], center_x - width // 2 + width + 18)
            bottom = min(roi[3], center_y - height // 2 + height + 18)
            if right - left < width or bottom - top < height:
                continue
            resized = template if scale == 1 else cv2.resize(template, size, interpolation=cv2.INTER_LINEAR)
            if np.std(resized, axis=(0, 1)).max() < 2:
                continue
            scores = cv2.matchTemplate(frame[top:bottom, left:right], resized, cv2.TM_CCOEFF_NORMED)
            _, score, _, (offset_x, offset_y) = cv2.minMaxLoc(scores)
            x, y = left + offset_x, top + offset_y
            point = x + width // 2, y + height // 2
            if score > best_match and math.dist(point, candidate.point) <= 18:
                best_match = score
                best = Candidate("cnn+template", (x, y, x + width, y + height), point, candidate.score, index)
    return best, best_match


def locate_cnn(
    model: BobberCNN, before: list[np.ndarray], after: list[np.ndarray], roi: Rect,
    templates: tuple[np.ndarray, ...] = (),
) -> tuple[list[Candidate], bool, Candidate | None]:
    changed_pixels, change = frame_change(before, after, roi)
    changed = float(changed_pixels.mean()) > 0.18
    support = None
    suggestions = []
    if not changed:
        support = cv2.blur(changed_pixels.astype(np.float32), (17, 17))
        np.minimum(support * 4, 1, out=support)
        suggestions = _difference_candidates(changed_pixels, change, roi, after[1].shape[0])
    peaks, winner = model.locate(before, after, roi, support)
    if peaks and templates:
        refined = [_refine(after[1], peak, templates, roi) for peak in peaks]
        if winner is not None and not changed:
            adjusted = refined[0][0]
            if adjusted.point != winner.point:
                scores = model._near_scores([*before, after[0], after[2]], adjusted.point, roi)
                if max(scores[3:]) >= MIN_STABILITY and max(scores[3:]) - max(scores[:3]) >= MIN_NOVELTY:
                    winner = adjusted
            refined[0] = winner, refined[0][1]
        else:
            refined.sort(key=lambda item: item[1], reverse=True)
        peaks = [candidate for candidate, _ in refined]
    return peaks[:3] + suggestions, changed, winner if not changed else None
