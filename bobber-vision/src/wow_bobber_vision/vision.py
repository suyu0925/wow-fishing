from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# Rectangles use client pixels and an exclusive right and bottom edge.
Rect = tuple[int, int, int, int]
Templates = np.ndarray | tuple[np.ndarray, ...] | None
FRAMES_PER_BURST = 3
MAX_CANDIDATES = 3


@dataclass(frozen=True)
class Candidate:
    method: str
    box: Rect
    point: tuple[int, int]
    score: float
    template_index: int | None = None


def search_region(width: int, height: int, roi: list[int] | None) -> Rect:
    if roi is None:
        return width // 10, height // 7, width * 9 // 10, height * 4 // 5
    left, top, roi_width, roi_height = roi
    right, bottom = left + roi_width, top + roi_height
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("搜索区域必须位于截图内部，宽和高必须大于零")
    return left, top, right, bottom


def detect(
    before: list[np.ndarray],
    after: list[np.ndarray],
    roi: Rect,
    template: Templates = None,
) -> tuple[list[Candidate], bool]:
    if len(before) != FRAMES_PER_BURST or len(after) != FRAMES_PER_BURST:
        raise ValueError("抛竿前后各需要三帧")
    height, width = after[0].shape[:2]
    if any(frame.shape != (height, width, 3) for frame in before + after):
        raise ValueError("所有截图必须具有相同的 RGB 尺寸")
    validate_templates(template, roi)
    left, top, right, bottom = roi
    changed, change = frame_change(before, after, roi)
    scene_changed = float(changed.mean()) > 0.18
    matches = [
        candidate
        for index, image in enumerate(_template_images(template))
        for candidate in _template_candidates(after[1][top:bottom, left:right], image, roi, index)
    ]
    candidates = []
    for match in sorted(matches, key=lambda candidate: candidate.score, reverse=True):
        if any(
            _contains_point(other.box, match.point) and _contains_point(match.box, other.point)
            for other in candidates
        ):
            continue
        candidates.append(match)
        if len(candidates) == MAX_CANDIDATES:
            break
    if not scene_changed:
        candidates.extend(_difference_candidates(changed, change, roi, height))
    return candidates, scene_changed


def frame_change(
    before: list[np.ndarray], after: list[np.ndarray], roi: Rect,
) -> tuple[np.ndarray, np.ndarray]:
    left, top, right, bottom = roi
    before_roi = [frame[top:bottom, left:right] for frame in before]
    after_roi = [frame[top:bottom, left:right] for frame in after]
    baseline = _median_frame(before_roi)
    current = _median_frame(after_roi)
    change = _max_channel(cv2.absdiff(baseline, current))
    low = cv2.min(cv2.min(before_roi[0], before_roi[1]), before_roi[2])
    high = cv2.max(cv2.max(before_roi[0], before_roi[1]), before_roi[2])
    motion = _max_channel(cv2.subtract(high, low)).astype(np.uint16)
    threshold = np.maximum(24, (motion * 3 + 25) // 2)
    return change >= threshold, change


def confirmed_landing(
    before: list[np.ndarray], after: list[np.ndarray], roi: Rect,
    template: Templates, candidates: list[Candidate], scene_changed: bool,
) -> Candidate | None:
    """Accept a new template match that stays in roughly the same place across a burst."""
    matches = [candidate for candidate in candidates if candidate.method == "template"]
    if scene_changed or not matches or matches[0].score < 0.75:
        return None
    best = matches[0]
    if len(matches) > 1 and best.score - matches[1].score < 0.06:
        return None
    image = _template_images(template)[best.template_index or 0]
    left, top, right, bottom = best.box
    margin = max(3, round(max(right - left, bottom - top) * 0.35))
    x1, y1 = max(roi[0], left - margin), max(roi[1], top - margin)
    x2, y2 = min(roi[2], right + margin), min(roi[3], bottom + margin)

    def local_score(frame: np.ndarray) -> float:
        scores = cv2.matchTemplate(frame[y1:y2, x1:x2], image, cv2.TM_CCOEFF_NORMED)
        return float(scores.max())

    stable_score = min(local_score(frame) for frame in after)
    if stable_score < 0.68:
        return None
    if stable_score - max(local_score(frame) for frame in before) < 0.13:
        return None
    return best


def _template_images(template: Templates) -> tuple[np.ndarray, ...]:
    if template is None:
        return ()
    return (template,) if isinstance(template, np.ndarray) else template


def _contains_point(box: Rect, point: tuple[int, int]) -> bool:
    left, top, right, bottom = box
    horizontal, vertical = point
    return left <= horizontal < right and top <= vertical < bottom


def _median_frame(frames: list[np.ndarray]) -> np.ndarray:
    return cv2.max(
        cv2.min(frames[0], frames[1]), cv2.min(cv2.max(frames[0], frames[1]), frames[2]),
    )


def _max_channel(frame: np.ndarray) -> np.ndarray:
    red, green, blue = cv2.split(frame)
    return cv2.max(cv2.max(red, green), blue)


def _difference_candidates(
    changed: np.ndarray, change: np.ndarray, roi: Rect, frame_height: int
) -> list[Candidate]:
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, labels, components, centers = cv2.connectedComponentsWithStats(mask)
    left, top = roi[:2]
    scale = frame_height / 1080
    max_extent = max(16, round(48 * scale))
    min_area = max(5, round(12 * scale**2))
    candidates = []
    for label, (x, y, width, height, area) in enumerate(components[1:], start=1):
        if not (min_area <= area and 2 <= width <= max_extent and 2 <= height <= max_extent):
            continue
        local = labels[y:y + height, x:x + width] == label
        strength = change[y:y + height, x:x + width][local].mean() / 255
        compactness = area / (width * height)
        score = float(strength * (0.5 + 0.5 * compactness))
        center_x, center_y = centers[label]
        candidates.append(Candidate(
            "difference",
            (left + int(x), top + int(y), left + int(x + width), top + int(y + height)),
            (left + round(center_x), top + round(center_y)),
            score,
        ))
    return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[:MAX_CANDIDATES]


def validate_templates(template: Templates, roi: Rect) -> None:
    left, top, right, bottom = roi
    for index, image in enumerate(_template_images(template), start=1):
        height, width = image.shape[:2]
        if (height < 3 or width < 3 or height > bottom - top or width > right - left
                or np.std(image, axis=(0, 1)).max() < 2):
            raise ValueError(f"第 {index} 张模板须包含有纹理的 RGB 图像，尺寸介于 3×3 与搜索区域之间")


def _template_candidates(
    frame: np.ndarray, template: np.ndarray, roi: Rect, template_index: int,
) -> list[Candidate]:
    height, width = template.shape[:2]
    matches = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
    left, top = roi[:2]
    candidates = []
    for _ in range(MAX_CANDIDATES):
        _, score, _, (x, y) = cv2.minMaxLoc(matches)
        if score < 0.65:
            break
        x1, y1 = left + x, top + y
        candidates.append(Candidate(
            "template", (x1, y1, x1 + width, y1 + height),
            (x1 + width // 2, y1 + height // 2), score, template_index,
        ))
        matches[max(0, y - height + 1):y + height, max(0, x - width + 1):x + width] = -1
    return candidates
