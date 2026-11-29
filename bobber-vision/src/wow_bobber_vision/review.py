from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PIL import Image


def _point(value: object, size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(coordinate) is not int for coordinate in value)
        or not (0 <= value[0] < size[0] and 0 <= value[1] < size[1])
    ):
        raise ValueError("标注点必须位于截图内")
    return value[0], value[1]


@dataclass(frozen=True)
class Review:
    analysis: Path
    screenshot: Path
    image_size: tuple[int, int]
    predicted: tuple[int, int] | None

    @classmethod
    def load(cls, analysis: Path) -> Review:
        analysis = analysis.resolve()
        screenshot = analysis.parent.parent / "after_2.png"
        with Image.open(screenshot) as image:
            size = image.size
        report = json.loads((analysis / "candidates.json").read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or report.get("schema_version") != 1
            or report.get("image_size") != list(size)
            or not isinstance(report.get("candidates"), list)
        ):
            raise ValueError("candidates.json 的版本或截图尺寸不匹配")
        candidates = report["candidates"]
        if candidates and not isinstance(candidates[0], dict):
            raise ValueError("candidates.json 中的首选候选无效")
        predicted = _point(candidates[0].get("point"), size) if candidates else None
        return cls(analysis, screenshot, size, predicted)

    def latest(self) -> dict | None:
        files = sorted((self.analysis / "reviews").glob("*.json"))
        return json.loads(files[-1].read_text(encoding="utf-8")) if files else None

    def save(self, verdict: str, point: tuple[int, int] | None = None) -> dict:
        if verdict == "correct" and self.predicted is not None:
            truth = self.predicted
        elif verdict == "corrected":
            truth = _point(point, self.image_size)
        elif verdict == "no_bobber":
            truth = None
        else:
            raise ValueError("请确认已有标记，或在截图上指出真实浮标")
        now = datetime.now(timezone.utc)
        identifier = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
        record = {
            "schema_version": 1,
            "review_id": identifier,
            "created_at_utc": now.isoformat(),
            "screenshot": self.screenshot.name,
            "image_size": self.image_size,
            "verdict": verdict,
            "predicted_point": self.predicted,
            "actual_point": truth,
        }
        directory = self.analysis / "reviews"
        directory.mkdir(exist_ok=True)
        pending = directory / f"{identifier}.tmp"
        try:
            pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            pending.replace(directory / f"{identifier}.json")
        finally:
            pending.unlink(missing_ok=True)
        return record
