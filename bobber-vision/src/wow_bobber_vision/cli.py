from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .cnn import BobberCNN, locate_cnn
from .review import Review
from .vision import (
    FRAMES_PER_BURST, Candidate, Rect, confirmed_landing, detect, search_region, validate_templates,
)

if TYPE_CHECKING:
    from .pickup_timing import PickupTiming
    from .review_overlay import ReviewOverlay
    from .windows import Burst, WindowsCapture
    from .windows_pickup import WindowsPickup


CAST_SETTLE_SECONDS = 1.0
RECOVERABLE_ROUND_ENDS = {
    "bite_during_review": "在复核期间已上钩",
    "review_timeout": "浮标复核已超时",
    "no_bobber": "未找到浮标",
    "landing_not_captured": "未捕获浮标落水画面",
    "timeout": "超时",
}


def _artifact_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    if source_root.name == "bobber-vision" and (source_root / "pyproject.toml").is_file():
        return source_root / "artifacts"
    return Path.cwd() / "artifacts"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wow-bobber-vision", description="浮标定位预览")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="用热键采集并预览浮标候选")
    dry_run = commands.add_parser("dry-run", help="手动抛竿并模拟本轮拾取时机")
    pickup = commands.add_parser("pickup", help="手动抛竿并尝试一次真实右键拾取")
    cast = commands.add_parser("cast", help="自动连续抛竿、定位并尝试拾取")
    cast.add_argument("--cast-key", required=True, help="游戏中绑定钓鱼的按键，例如 F8 或 middle（鼠标中键）")
    cast.add_argument(
        "--rounds", type=int, default=1,
        help="自动抛竿轮数，默认 1，设置为 0 表示无限循环",
    )
    cast.add_argument("--auto-vision", action="store_true", help="允许经跨帧核验的 CNN 候选自动进入等待上钩")
    cast.add_argument("--no-review", action="store_true", help="跳过复核，自动锁定首选候选；无候选则跳过本轮")
    artifacts = _artifact_root()
    for live in (capture, dry_run, pickup, cast):
        live.add_argument("--output", type=Path, default=artifacts / "captures")
        live.add_argument("--window-title", help="目标窗口标题片段，默认匹配魔兽世界")
    for timing, log_folder in ((dry_run, "dry-runs"), (pickup, "pickups"), (cast, "casts")):
        timing.add_argument("--model", type=Path, required=True, help="已导出的音频模型目录")
        timing.add_argument("--device-index", type=int, help="WASAPI 回环设备索引")
        timing.add_argument("--round-timeout", type=float, default=30, help="落水截图后等待的秒数，默认 %(default)s 秒")
        timing.add_argument("--log-dir", type=Path, default=artifacts / log_folder)
    analyze = commands.add_parser("analyze", help="用已保存的截图重新计算候选")
    analyze.add_argument("--session", type=Path, required=True)
    train = commands.add_parser("train-vision", help="用人工复核的截图训练、校准并回放浮标 CNN")
    train.add_argument("--captures", type=Path, default=artifacts / "captures")
    train.add_argument("--output", type=Path, required=True, help="新的模型输出目录")
    train.add_argument("--epochs", type=int, default=25)
    train.add_argument("--template", type=Path, help="用于回放对照的模板文件或目录，默认读取 artifacts/templates")
    inspect = commands.add_parser("inspect-data", help="查看浮标训练数据的摘要和标注详情")
    inspect.add_argument("--captures", type=Path, default=artifacts / "captures", help="采集目录，默认读取 artifacts/captures")
    inspect.add_argument("--session", help="只查看指定采集轮次，填入采集目录下的轮次目录名")
    inspect.add_argument("--limit", type=int, default=10, help="显示最近的标注条数，默认 %(default)s，0 表示全部")
    inspect_mode = inspect.add_mutually_exclusive_group()
    inspect_mode.add_argument("--json", action="store_true", help="以 JSON 输出摘要和详情")
    inspect_mode.add_argument("--ui", action="store_true", help="在浏览器中查看全部已标注轮次的截图和标记")
    review = commands.add_parser("review", help="打开已保存的一轮浮标识别复核窗口")
    review.add_argument("--session", type=Path, required=True)
    review.add_argument("--analysis", help="分析目录名，默认使用最近一次分析")
    for command in (capture, dry_run, pickup, cast, analyze):
        command.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
        command.add_argument("--vision-model", type=Path, help="浮标 CNN 模型目录")
        help_text = "同一游戏缩放下裁出的浮标 PNG 或包含 PNG 的目录"
        if command is cast:
            help_text += "，未启用 CNN 时默认读取 artifacts/templates"
        command.add_argument("--template", type=Path, help=help_text)
    args = parser.parse_args(argv)
    try:
        if args.command == "cast" and args.rounds < 0:
            raise ValueError("--rounds 必须是非负整数，0 表示无限循环")
        if args.command == "review":
            _review_saved(args.session, args.analysis)
        elif args.command == "train-vision":
            from .cnn_training import train_cnn

            templates = (
                _load_templates(args.template) if args.template is not None
                else _load_templates(artifacts / "templates", fallback=artifacts / "bobber-template.png")
            )
            train_cnn(args.captures, args.output, args.epochs, templates)
        elif args.command == "inspect-data":
            if args.ui:
                from .data_ui import open_data_viewer

                open_data_viewer(args.captures, session=args.session)
                return 0
            from .data_viewer import format_report, inspect_data

            report = inspect_data(args.captures, session=args.session, limit=args.limit)
            if args.json:
                print(json.dumps(report, indent=2), flush=True)
            else:
                print(format_report(report, single_session=args.session is not None), flush=True)
        else:
            args.detector = BobberCNN(args.vision_model) if args.vision_model is not None else None
            if args.command == "cast" and args.auto_vision and args.detector is None:
                raise ValueError("--auto-vision 需要 --vision-model")
            if args.command == "cast" and args.template is None and args.detector is None:
                templates = _load_templates(artifacts / "templates", fallback=artifacts / "bobber-template.png")
            else:
                templates = _load_templates(args.template)
            if args.command != "analyze":
                _capture(args, templates)
            else:
                _analyze(args.session, args.roi, templates, args.detector)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


def _capture(args: argparse.Namespace, templates: tuple[np.ndarray, ...]) -> None:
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

    with ExitStack() as stack:
        desktop = stack.enter_context(WindowsCapture())
        timing = None
        pickup = None
        binding = None
        if args.command in {"dry-run", "pickup", "cast"}:
            from .pickup_timing import PickupTiming

            if not math.isfinite(args.round_timeout) or args.round_timeout <= 0:
                raise ValueError("--round-timeout 必须是有限的正数")
            if args.command in {"pickup", "cast"}:
                from .windows_pickup import WindowsPickup, cast_key

                if args.command == "cast":
                    binding = cast_key(args.cast_key)
                pickup = stack.enter_context(WindowsPickup(desktop))
            timing = stack.enter_context(PickupTiming(
                desktop, args.model, args.device_index, args.round_timeout,
                _new_directory(args.log_dir) / "events.jsonl", pickup=pickup,
                cast_binding=args.cast_key.upper() if binding is not None else None,
            ))
            if pickup is None:
                print("确认点位后等待模拟拾取。Ctrl+Alt+K 可记录听到真实上钩的时间。", flush=True)
            elif binding is None:
                print("单轮实拾取。确认点位后，上钩时发送一次右键，随后退出。", flush=True)
        overlay = stack.enter_context(ReviewOverlay(
            desktop, on_review=timing.review if timing is not None else None,
            on_timeout=(lambda: timing.review(None, timed_out=True)) if timing is not None else None,
        ))
        desktop.register_hotkeys(
            include_bite=args.command == "dry-run", stop_on_main=pickup is None,
            include_landing=binding is None,
        )
        if binding is not None:
            rounds_text = "无限循环" if args.rounds == 0 else f"最多 {args.rounds} 轮"
            print(
                f"切到游戏，按 Ctrl+Alt+B 启动自动钓鱼（{rounds_text}）。"
                f"抛竿键 {args.cast_key.upper()}，Ctrl+Alt+J 急停。",
                flush=True,
            )
        else:
            print("切到游戏。Ctrl+Alt+B 采集抛竿前画面，Ctrl+Alt+N 采集浮标落水后的画面。", flush=True)
            print("每轮识别后自动显示复核按钮。Ctrl+Alt+J 退出。", flush=True)
        print("保持镜头不动，截图时把鼠标移出水面。", flush=True)
        before: Burst | None = None
        rounds_started = 0
        while True:
            if pickup is not None and pickup.stopped.is_set():
                timing.finish("emergency_stop")
                print("已急停。", flush=True)
                break
            if pickup is not None and timing.completed and binding is None:
                break
            try:
                overlay.update()
                hotkey = desktop.next_hotkey()
            except (OSError, ValueError) as exc:
                print(f"截图预览：{exc}", file=sys.stderr, flush=True)
                if binding is not None and timing.round is not None and timing.round.review_started_sample is not None:
                    timing.finish("review_failed")
                continue
            if hotkey is None:
                if timing is not None and timing.update() and binding is None:
                    overlay.close()
                if binding is not None and timing.completed:
                    reason = timing.last_finish_reason
                    recovery_message = RECOVERABLE_ROUND_ENDS.get(reason)
                    if reason != "pickup_sent" and recovery_message is None:
                        print(f"本轮已停止：{reason}", flush=True)
                        break
                    if args.rounds != 0 and rounds_started >= args.rounds:
                        print(f"已达到 {rounds_started} 轮运行上限。", flush=True)
                        break
                    if pickup.stopped.is_set():
                        continue
                    assert before is not None
                    overlay.close()
                    if recovery_message is not None:
                        print(f"第 {rounds_started} 轮{recovery_message}，准备重新抛竿。", flush=True)
                        timing.loop_recovering(reason, rounds_started)
                    try:
                        next_before = desktop.capture_burst(titles)
                    except (OSError, ValueError) as exc:
                        timing.loop_stopped("capture_failed", detail=str(exc))
                        print(f"无法采集下一轮抛竿前画面，{exc}", file=sys.stderr, flush=True)
                        break
                    if next_before.window != before.window:
                        timing.loop_stopped("window_changed")
                        print("游戏窗口已变化，已停止自动抛竿。", flush=True)
                        break
                    before = next_before
                    rounds_started += 1
                    timing.loop_started(rounds_started)
                    _automatic_round(args, templates, titles, desktop, overlay, timing, pickup, before, binding)
                time.sleep(0.02)
                continue
            if hotkey == 3:
                break
            if hotkey == 4 and timing is not None:
                timing.mark_bite()
                continue
            if binding is not None:
                assert timing is not None and pickup is not None
                if hotkey == 1 and rounds_started == 0:
                    try:
                        before = desktop.capture_burst(titles)
                    except (OSError, ValueError) as exc:
                        print(f"无法采集抛竿前画面，{exc}", file=sys.stderr, flush=True)
                        continue
                    rounds_started += 1
                    print(f"开始第 {rounds_started} 轮自动抛竿。", flush=True)
                    timing.loop_started(rounds_started)
                    _automatic_round(args, templates, titles, desktop, overlay, timing, pickup, before, binding)
                continue
            try:
                if hotkey == 1:
                    if timing is not None:
                        timing.finish("new_round")
                        if pickup is not None and timing.completed:
                            break
                    overlay.close()
                    before = None
                    before = desktop.capture_burst(titles)
                    print("已采集抛竿前画面，可以抛竿。", flush=True)
                    continue
                if before is None:
                    print("请先按 Ctrl+Alt+B 采集抛竿前画面。", flush=True)
                    continue
                landed_ns = time.monotonic_ns()
                landed_sample = timing.sample if timing is not None else 0
                after = desktop.capture_burst(titles)
                if after.window != before.window:
                    before = None
                    raise ValueError("两次截图的窗口或位置不同，请重新采集抛竿前画面")
                session = _save_capture(args.output, before, after)
                before = None
                analysis, candidates = _analyze(session, args.roi, templates, args.detector)
                if _offer_review(desktop, overlay, after, analysis, candidates) and timing is not None:
                    timing.begin(session.name, after.window, landed_sample, landed_ns, analysis)
            except (OSError, ValueError, cv2.error) as exc:
                print(f"截图预览：{exc}", file=sys.stderr, flush=True)


def _offer_review(
    desktop: WindowsCapture, overlay: ReviewOverlay, after: Burst,
    analysis: Path, candidates: list[Candidate],
) -> bool:
    review = Review.load(analysis)
    if candidates:
        try:
            desktop.show_marker(after.window, candidates[0])
        except OSError as exc:
            print(f"无法绘制候选十字，可在修正位置中查看，{exc}", file=sys.stderr)
    if overlay.show(review, after.window):
        return True
    desktop.hide_marker()
    print("游戏已失焦或窗口有变化，可以用 review 打开刚才的截图。", flush=True)
    return False


def _automatic_round(
    args: argparse.Namespace, templates: tuple[np.ndarray, ...], titles: tuple[str, ...],
    desktop: WindowsCapture, overlay: ReviewOverlay, timing: PickupTiming,
    pickup: WindowsPickup, before: Burst, binding: int,
) -> None:
    baseline = [np.asarray(frame) for frame in before.frames]
    height, width = baseline[0].shape[:2]
    roi = search_region(width, height, args.roi)
    validate_templates(templates, roi)
    session = _new_directory(args.output)
    if not timing.cast(session.name, before.window, binding):
        return
    print("已发送抛竿键，等待浮标落水。", flush=True)
    timing.overlay.show("已发送抛竿键，等待浮标落水", "info")
    if pickup.stopped.wait(CAST_SETTLE_SECONDS):
        return
    print("正在查找浮标。", flush=True)
    search_until = time.monotonic_ns() + 4_000_000_000
    candidate = None
    after = None
    evaluated = None
    while time.monotonic_ns() < search_until:
        if pickup.stopped.is_set() or timing.update():
            return
        try:
            after = desktop.capture_burst(titles)
        except (ValueError, OSError) as exc:
            timing.locating_finished(str(exc))
            timing.finish("capture_failed")
            print(f"已结束本轮，{exc}", flush=True)
            return
        if after.window != before.window:
            timing.finish("window_changed")
            return
        landed_ns, landed_sample = time.monotonic_ns(), timing.sample
        if args.detector is not None:
            if args.auto_vision or args.no_review:
                frames = [np.asarray(frame) for frame in after.frames]
                candidates, changed, proposal = locate_cnn(args.detector, baseline, frames, roi, templates)
                evaluated = candidates, changed
                candidate = proposal
        elif templates:
            frames = [np.asarray(frame) for frame in after.frames]
            candidates, changed = detect(baseline, frames, roi, templates)
            evaluated = candidates, changed
            candidate = confirmed_landing(baseline, frames, roi, templates, candidates, changed)
        if candidate is not None:
            break
        pickup.stopped.wait(0.06)
    if pickup.stopped.is_set():
        return
    if after is None:
        timing.finish("landing_not_captured")
        return

    reason = "confirmed"
    if candidate is None and args.no_review:
        if evaluated is None:
            frames = [np.asarray(frame) for frame in after.frames]
            evaluated = detect(baseline, frames, roi, templates)
        candidates, _ = evaluated
        if candidates:
            candidate = candidates[0]
            reason = "best_candidate"
            print(f"免复核模式锁定首选点 {candidate.point}，视觉得分 {candidate.score:.3f}。", flush=True)
        else:
            reason = "no_bobber"
            print("本轮没有浮标候选，已跳过。", flush=True)
    elif candidate is None:
        reason = "review_required"
        print("本轮已抛竿，浮标定位需要复核，请在游戏覆盖层确认位置。", flush=True)
    timing.locating_finished(reason)
    _write_capture(session, before, after)
    analysis, candidates = _analyze(session, args.roi, templates, args.detector, evaluated=evaluated)
    timing.begin(session.name, after.window, landed_sample, landed_ns, analysis)
    if candidate is not None:
        timing.arm(candidate.point, score=candidate.score)
        if timing.round is not None:
            try:
                desktop.show_marker(after.window, candidate, seconds=1.0)
            except OSError as exc:
                print(f"无法绘制候选十字，{exc}", file=sys.stderr)
    elif args.no_review:
        timing.finish("no_bobber")
    elif _offer_review(desktop, overlay, after, analysis, candidates):
        timing.start_review()
    else:
        timing.finish("window_changed")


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
    _write_capture(directory, before, after)
    return directory


def _write_capture(directory: Path, before: Burst, after: Burst) -> None:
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


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def _load_templates(source: Path | None, *, fallback: Path | None = None) -> tuple[np.ndarray, ...]:
    if source is None:
        return ()
    if fallback is not None or source.is_dir():
        paths = sorted(path for path in source.glob("*") if path.suffix.lower() == ".png" and path.is_file())
        if not paths:
            if fallback is None:
                raise ValueError(f"模板目录没有 PNG，{source.resolve()}")
            paths = [fallback] if fallback.is_file() else []
    else:
        paths = [source]
    images = tuple(_load_image(path) for path in paths)
    if images:
        print(f"已加载 {len(images)} 张浮标模板，{paths[0].resolve().parent}", flush=True)
    return images


def _analyze(
    session: Path, roi_option: list[int] | None, templates: tuple[np.ndarray, ...],
    model: BobberCNN | None = None, *, evaluated: tuple[list[Candidate], bool] | None = None,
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
    if evaluated is not None:
        candidates, scene_changed = evaluated
    elif model is not None:
        candidates, scene_changed, _ = locate_cnn(model, before, after, roi, templates)
    else:
        candidates, scene_changed = detect(before, after, roi, templates)
    destination = _new_directory(session / "analyses")
    _save_preview(destination / "preview.png", after[1], roi, candidates)
    template_files = []
    for index, image in enumerate(templates, start=1):
        name = "template.png" if index == 1 else f"template-{index}.png"
        Image.fromarray(image).save(destination / name)
        template_files.append(name)
    _write_json(destination / "candidates.json", {
        "schema_version": 1,
        "image_size": [width, height],
        "search_box": roi,
        "large_scene_change": scene_changed,
        "template_used": bool(templates),
        "template_files": template_files,
        **({"vision_model": model.info} if model is not None else {}),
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
