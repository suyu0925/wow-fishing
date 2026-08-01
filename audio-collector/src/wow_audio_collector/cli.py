from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .audio import (
    AudioCaptureError,
    AudioDependencyError,
    choose_loopback_device,
    discover_loopback_devices,
)
from .collector import Collector
from .config import ConfigError, HotkeyConfig, RecorderConfig, load_config
from .dataset import DatasetBuildError, build_dataset
from .feedback import OverlayError
from .hotkeys import HotkeyDependencyError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wow-audio-collector",
        description="魔兽世界钓鱼上钩音频样本采集器",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    devices_parser = subparsers.add_parser("devices", help="列出系统回环录音设备")
    devices_parser.set_defaults(handler=_handle_devices)

    record_parser = subparsers.add_parser("record", help="开始一个录音标注会话")
    record_parser.add_argument("--config", type=Path, help="JSON 配置文件")
    record_parser.add_argument(
        "--mode",
        choices=("fishing", "negative-only"),
        default="fishing",
        help="会话模式，默认 fishing",
    )
    record_parser.add_argument("--data-dir", type=Path, help="数据根目录")
    record_parser.add_argument("--device-index", type=int, help="回环设备索引")
    record_parser.add_argument("--sample-rate", type=int, help="输出采样率")
    record_parser.add_argument("--chunk-seconds", type=int, help="WAV 分段秒数")
    record_parser.add_argument("--queue-seconds", type=int, help="写盘队列缓冲秒数")
    record_parser.add_argument("--note", help="会话备注")
    record_parser.add_argument("--positive-hotkey", help="正样本热键")
    record_parser.add_argument("--hard-negative-hotkey", help="困难负样本热键")
    record_parser.add_argument("--undo-hotkey", help="撤销热键")
    record_parser.add_argument("--pause-resume-hotkey", help="暂停/恢复热键")
    record_parser.add_argument("--quit-hotkey", help="结束热键")
    record_parser.set_defaults(handler=_handle_record)

    build_parser = subparsers.add_parser("build", help="从录音会话生成训练样本")
    build_parser.add_argument("--session", type=Path, required=True, help="会话目录")
    build_parser.add_argument("--output", type=Path, help="输出数据集目录")
    build_parser.add_argument("--pre-seconds", type=float, default=1.5)
    build_parser.add_argument("--post-seconds", type=float, default=0.5)
    build_parser.add_argument("--negative-window-seconds", type=float, default=2.0)
    build_parser.add_argument("--negative-hop-seconds", type=float, default=2.0)
    build_parser.add_argument("--negative-exclusion-seconds", type=float, default=1.0)
    build_parser.set_defaults(handler=_handle_build)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        AudioCaptureError,
        AudioDependencyError,
        ConfigError,
        DatasetBuildError,
        HotkeyDependencyError,
        OverlayError,
        OSError,
        ValueError,
    ) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1


def _handle_devices(args: argparse.Namespace) -> int:
    del args
    devices = discover_loopback_devices()
    if not devices:
        print("没有发现 WASAPI Loopback 设备")
        return 1
    for device in devices:
        marker = "*" if device.is_default else " "
        print(
            f"{marker} [{device.index}] {device.name} | "
            f"{device.sample_rate} Hz | {device.channels} channels"
        )
    return 0


def _handle_record(args: argparse.Namespace) -> int:
    config = _apply_record_overrides(load_config(args.config), args)
    devices = discover_loopback_devices()
    device = choose_loopback_device(devices, config.device_index)
    print(
        f"使用音频设备 [{device.index}] {device.name} "
        f"({device.sample_rate} Hz, {device.channels} channels)"
    )
    collector = Collector(
        config=config,
        mode=args.mode,
        device=device,
        note=args.note,
    )
    collector.run()
    return 0


def _handle_build(args: argparse.Namespace) -> int:
    summary = build_dataset(
        session_dir=args.session,
        output_dir=args.output,
        pre_seconds=args.pre_seconds,
        post_seconds=args.post_seconds,
        negative_window_seconds=args.negative_window_seconds,
        negative_hop_seconds=args.negative_hop_seconds,
        negative_exclusion_seconds=args.negative_exclusion_seconds,
    )
    print(f"数据集目录: {summary.dataset_dir}")
    print(f"清单文件: {summary.manifest_path}")
    print(f"音频长度: {summary.total_audio_frames / summary.sample_rate:.3f}s")
    if summary.counts:
        for label, count in sorted(summary.counts.items()):
            print(f"{label}: {count}")
    else:
        print("没有生成样本")
    return 0


def _apply_record_overrides(
    config: RecorderConfig, args: argparse.Namespace
) -> RecorderConfig:
    hotkeys = config.hotkeys.as_dict()
    hotkey_overrides = {
        "positive": args.positive_hotkey,
        "hard_negative": args.hard_negative_hotkey,
        "undo": args.undo_hotkey,
        "pause_resume": args.pause_resume_hotkey,
        "quit": args.quit_hotkey,
    }
    for name, value in hotkey_overrides.items():
        if value is not None:
            hotkeys[name] = value
    if len(set(hotkeys.values())) != len(hotkeys):
        raise ConfigError("每个操作必须使用不同的热键")

    return replace(
        config,
        data_dir=args.data_dir if args.data_dir is not None else config.data_dir,
        device_index=(
            args.device_index if args.device_index is not None else config.device_index
        ),
        sample_rate=(
            _positive_override(args.sample_rate, "sample_rate")
            if args.sample_rate is not None
            else config.sample_rate
        ),
        chunk_seconds=(
            _positive_override(args.chunk_seconds, "chunk_seconds")
            if args.chunk_seconds is not None
            else config.chunk_seconds
        ),
        queue_seconds=(
            _positive_override(args.queue_seconds, "queue_seconds")
            if args.queue_seconds is not None
            else config.queue_seconds
        ),
        hotkeys=HotkeyConfig(**hotkeys),
    )


def _positive_override(value: int, name: str) -> int:
    if value <= 0:
        raise ConfigError(f"{name} 必须是正整数")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
