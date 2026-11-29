from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import TrainingConfigError, load_config
from .data import audit_dataset
from .listening import listen
from .model import ModelContractError
from .splitting import SplitError, create_split
from .training import TrainingError, run_training, score_wav


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wow-audio-trainer", description="魔兽世界钓鱼音频数据与训练工具"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="审计原始会话和派生数据集")
    audit_parser.add_argument("--config", type=Path, required=True)
    audit_parser.set_defaults(handler=_handle_audit)

    split_parser = subparsers.add_parser("split", help="创建不可覆盖的会话级划分")
    split_parser.add_argument("--config", type=Path, required=True)
    split_parser.add_argument("--name", required=True)
    split_parser.set_defaults(handler=_handle_split)

    run_parser = subparsers.add_parser("run", help="训练、评估并导出模型")
    run_parser.add_argument("--config", type=Path, required=True)
    mode = run_parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", type=Path)
    mode.add_argument("--development", action="store_true")
    run_parser.set_defaults(handler=_handle_run)

    score_parser = subparsers.add_parser("score", help="对单窗口或长 WAV 滑窗评分")
    score_parser.add_argument("--model", type=Path, required=True)
    score_parser.add_argument("--wav", type=Path, required=True)
    score_parser.set_defaults(handler=_handle_score)

    listen_parser = subparsers.add_parser("listen", help="实时监听系统音频并提示上钩候选")
    listen_parser.add_argument("--model", type=Path, required=True, help="模型目录")
    listen_parser.add_argument("--device-index", type=int, help="WASAPI 回环设备索引")
    listen_parser.add_argument("--overlay", action="store_true", help="显示无声屏幕提示")
    listen_parser.add_argument("--seconds", type=float, help="监听秒数，默认按 Ctrl+C 停止")
    listen_parser.set_defaults(handler=_handle_listen)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        ModelContractError,
        OSError,
        SplitError,
        TrainingConfigError,
        TrainingError,
        ValueError,
    ) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1


def _handle_audit(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    report = audit_dataset(config)
    destination = config.output_dir / "audits" / f"{report.dataset_hash}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    counts = report.counts
    print(f"数据哈希: {report.dataset_hash}")
    print(f"会话数: {len(report.sessions)}，样本数: {len(report.rows)}")
    print(
        "样本统计: "
        f"positive={counts.get('positive', 0)}, "
        f"hard_negative={counts.get('hard_negative', 0)}, "
        f"verified_negative={counts.get('verified_negative', 0)}"
    )
    for issue in report.issues:
        location = f" [{issue.session_id}]" if issue.session_id else ""
        print(f"{issue.severity.upper()}{location} {issue.code}: {issue.message}")
    print(f"审计报告: {destination}")
    return 1 if report.errors else 0


def _handle_split(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    report = audit_dataset(config)
    plan = create_split(config, report, args.name)
    print(f"划分文件: {plan.path}")
    for name, stats in plan.stats.items():
        print(
            f"{name}: sessions={stats['session_count']}, "
            f"positive={stats['positive_count']}, negative={stats['negative_count']}"
        )
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    result = run_training(
        config,
        split_path=args.split,
        development=bool(args.development),
    )
    print(f"运行目录: {result.run_dir}")
    print(f"模型目录: {result.model_dir}")
    print(f"模型 ID: {result.model_id}")
    print(f"阈值: {result.threshold:.17g}")
    if result.development_only:
        print("警告: development_only=true；指标不是独立评估，不可用于生产判断")
    return 0


def _handle_score(args: argparse.Namespace) -> int:
    result = score_wav(args.model, args.wav)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _handle_listen(args: argparse.Namespace) -> int:
    listen(args.model, args.device_index, args.overlay, args.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
