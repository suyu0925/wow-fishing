from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .review import Review
from .vision import FRAMES_PER_BURST, Candidate, Rect, detect, search_region

if TYPE_CHECKING:
    from .windows import Burst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wow-bobber-vision", description="浮标定位预览")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="用热键采集并预览浮标候选")
    capture.add_argument("--output", type=Path, default=Path("artifacts/captures"))
    capture.add_argument("--window-title", help="目标窗口标题片段，默认匹配魔兽世界")
    analyze = commands.add_parser("analyze", help="用已保存的截图重新计算候选")
    analyze.add_argument("--session", type=Path, required=True)
    review = commands.add_parser("review", help="打开已保存的一轮浮标识别复核窗口")
    review.add_argument("--session", type=Path, required=True)
    review.add_argument("--analysis", help="分析目录名，默认使用最近一次分析")
    for command in (capture, analyze):
        command.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
        command.add_argument("--template", type=Path, help="同一游戏缩放下裁出的浮标 PNG")
    args = parser.parse_args(argv)
    try:
        if args.command == "review":
            _review_saved(args.session, args.analysis)
        else:
            template = _load_image(args.template) if args.template is not None else None
            if args.command == "capture":
                _capture(args, template)
            else:
                _analyze(args.session, args.roi, template)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, cv2.error) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


def _capture(args: argparse.Namespace, template: np.ndarray | None) -> None:
    if os.name != "nt":
        raise ValueError("窗口截图和热键需要 Windows")
    from .review_overlay import ReviewOverlay
    from .windows import WindowsCapture

    titles = ("world of warcraft", "魔兽世界")
    if args.window_title is not None:
        title = args.window_title.strip().casefold()
        if not title:
            raise ValueError("--window-title 必须填写实际窗口标题的一部分")
        titles = (title,)

    with WindowsCapture() as desktop, ReviewOverlay(desktop) as overlay:
        desktop.register_hotkeys()
        print("切到游戏。Ctrl+Alt+B 采集抛竿前画面，Ctrl+Alt+N 采集浮标落水后的画面。", flush=True)
        print("每轮识别后自动显示复核按钮。Ctrl+Alt+J 退出。", flush=True)
        print("保持镜头不动，截图时把鼠标移出水面。", flush=True)
        before: Burst | None = None
        while True:
            try:
                overlay.update()
                hotkey = desktop.next_hotkey()
                if hotkey is None:
                    time.sleep(0.02)
                    continue
                if hotkey == 3:
                    break
                if hotkey == 1:
                    overlay.close()
                    before = None
                    before = desktop.capture_burst(titles)
                    print("已采集抛竿前画面，可以抛竿。", flush=True)
                    continue
                if before is None:
                    print("请先按 Ctrl+Alt+B 采集抛竿前画面。", flush=True)
                    continue
                after = desktop.capture_burst(titles)
                if after.window != before.window:
                    before = None
                    raise ValueError("两次截图的窗口或位置不同，请重新采集抛竿前画面")
                session = _save_capture(args.output, before, after)
                before = None
                analysis, candidates = _analyze(session, args.roi, template)
                review = Review.load(analysis)
                if candidates:
                    try:
                        desktop.show_marker(after.window, candidates[0])
                    except OSError as exc:
                        print(f"无法绘制候选十字，可在修正位置中查看：{exc}", file=sys.stderr)
                if not overlay.show(review, after.window):
                    desktop.hide_marker()
                    print("游戏已失焦或窗口有变化，可以用 review 打开刚才的截图。", flush=True)
            except (OSError, ValueError, cv2.error) as exc:
                print(f"截图预览：{exc}", file=sys.stderr, flush=True)


def _review_saved(session: Path, name: str | None) -> None:
    if os.name != "nt":
        raise ValueError("复核窗口需要 Windows")
    from .review_overlay import ReviewOverlay
    from .windows import WindowsCapture

    analyses = session / "analyses"
    if name is not None:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("--analysis 必须是分析目录名")
        analysis = analyses / name
    else:
        reports = list(analyses.glob("*/candidates.json"))
        if not reports:
            raise ValueError("找不到已保存的分析，请先运行 analyze")
        analysis = max(reports, key=lambda path: (path.stat().st_mtime_ns, path.parent.name)).parent
    with WindowsCapture() as desktop, ReviewOverlay(desktop) as overlay:
        overlay.show(Review.load(analysis))
        while overlay.handle is not None:
            desktop.next_hotkey()
            overlay.update()
            time.sleep(0.02)


def _new_directory(parent: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    directory = parent / f"{stamp}Z-{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _save_capture(parent: Path, before: Burst, after: Burst) -> Path:
    directory = _new_directory(parent)
    left, top, right, bottom = before.window.bounds
    _write_json(directory / "capture.json", {
        "schema_version": 1,
        "window_title": before.window.title,
        "client_screen_bounds": [left, top, right, bottom],
        "image_size": [right - left, bottom - top],
        "dpi": before.window.dpi,
        "before_monotonic_ns": before.timestamps_ns,
        "after_monotonic_ns": after.timestamps_ns,
    })
    for phase, burst in (("before", before), ("after", after)):
        for index, frame in enumerate(burst.frames, start=1):
            frame.save(directory / f"{phase}_{index}.png", compress_level=3)
    return directory


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def _analyze(
    session: Path, roi_option: list[int] | None, template: np.ndarray | None
) -> tuple[Path, list[Candidate]]:
    metadata = json.loads((session / "capture.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise ValueError("capture.json 的 schema_version 必须为 1")
    before, after = [
        [_load_image(session / f"{phase}_{index}.png") for index in range(1, FRAMES_PER_BURST + 1)]
        for phase in ("before", "after")
    ]
    height, width = after[1].shape[:2]
    if metadata.get("image_size") != [width, height]:
        raise ValueError("截图尺寸与 capture.json 不一致")
    roi = search_region(width, height, roi_option)
    candidates, scene_changed = detect(before, after, roi, template)
    destination = _new_directory(session / "analyses")
    _save_preview(destination / "preview.png", after[1], roi, candidates)
    if template is not None:
        Image.fromarray(template).save(destination / "template.png")
    _write_json(destination / "candidates.json", {
        "schema_version": 1,
        "image_size": [width, height],
        "search_box": roi,
        "large_scene_change": scene_changed,
        "template_used": template is not None,
        "candidates": [asdict(candidate) for candidate in candidates],
    })
    if scene_changed:
        print("搜索区域变化过大，已跳过画面差分。", flush=True)
    if candidates:
        best = candidates[0]
        print(f"首选候选 {best.method} {best.point}，得分 {best.score:.3f}", flush=True)
    else:
        print("本轮未找到浮标候选。", flush=True)
    print(f"预览图 {destination.resolve() / 'preview.png'}", flush=True)
    return destination, candidates


def _save_preview(path: Path, frame: np.ndarray, roi: Rect, candidates: list[Candidate]) -> None:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = roi
    draw.rectangle((left, top, right - 1, bottom - 1), outline="#f4df94", width=1)
    for index, candidate in enumerate(candidates, start=1):
        left, top, right, bottom = candidate.box
        color = "#66f5ad" if candidate.method == "difference" else "#76ccff"
        x, y = candidate.point
        draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        draw.line((x - 4, y, x + 4, y), fill=color, width=1)
        draw.line((x, y - 4, x, y + 4), fill=color, width=1)
        label = f"{index}. {candidate.method} {candidate.score:.2f}"
        label_y = max(0, top - 16)
        box = draw.textbbox((left, label_y), label)
        draw.rectangle(box, fill="#111822")
        draw.text((left, label_y), label, fill=color)
    image.save(path, compress_level=3)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
