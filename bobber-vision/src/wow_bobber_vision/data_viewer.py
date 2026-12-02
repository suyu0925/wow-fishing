from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from .cnn_training import Label, _group_labels, _latest_review, _read_label


VERDICTS = {"correct": "识别正确", "corrected": "已修正", "no_bobber": "无浮标"}
STATUSES = {"reviewed": "已复核", "unreviewed": "待复核", "invalid": "复核无效"}


def inspect_data(root: Path, *, session: str | None, limit: int) -> dict:
    if limit < 0:
        raise ValueError("--limit 必须是非负整数")
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"采集目录不存在：{root}")

    labels: list[Label] = []
    details = []
    issues = []
    unreviewed = 0
    for capture in sorted(root.iterdir(), reverse=True):
        if not capture.is_dir() or (session is not None and capture.name != session):
            continue
        latest = _latest_review(capture)
        if latest is None and not (capture / "capture.json").is_file():
            continue
        detail = {
            "session": capture.name,
            "status": "unreviewed",
            "screenshot": str(capture / "after_2.png") if (capture / "after_2.png").is_file() else None,
        }
        if latest is None:
            unreviewed += 1
        else:
            detail["review_path"] = str(latest)
            try:
                label = _read_label(capture, latest)
            except (OSError, ValueError) as exc:
                detail["status"] = "invalid"
                issues.append({"session": capture.name, "review_path": str(latest), "message": str(exc)})
            else:
                labels.append(label)
                detail.update(
                    status="reviewed",
                    verdict=label.verdict,
                    image_size=label.image_size,
                    actual_point=label.actual,
                    predicted_point=label.predicted,
                    pixel_error=round(math.dist(label.actual, label.predicted), 2)
                    if label.actual is not None and label.predicted is not None else None,
                    preview=str(latest.parent.parent / "preview.png")
                    if (latest.parent.parent / "preview.png").is_file() else None,
                )
        if (session is not None or detail["status"] == "reviewed") and (limit == 0 or len(details) < limit):
            details.append(detail)

    if session is not None and not details:
        raise ValueError(f"找不到采集轮次：{session}")

    verdict_counts = Counter(label.verdict for label in labels)
    image_sizes = Counter(label.image_size for label in labels)
    groups = _group_labels(list(reversed(labels)))
    return {
        "schema_version": 1,
        "captures_root": str(root),
        "summary": {
            "capture_sessions": len(labels) + unreviewed + len(issues),
            "reviewed_sessions": len(labels),
            "unreviewed_sessions": unreviewed,
            "invalid_review_sessions": len(issues),
            "positive_labels": len(labels) - verdict_counts["no_bobber"],
            "verdict_counts": {verdict: verdict_counts[verdict] for verdict in VERDICTS},
            "image_sizes": {f"{width}x{height}": count for (width, height), count in sorted(image_sizes.items())},
            "time_groups": [
                {
                    "count": len(group),
                    "first_session": group[0].session.name,
                    "last_session": group[-1].session.name,
                    "positive_labels": sum(label.actual is not None for label in group),
                }
                for group in groups
            ],
        },
        "details": details,
        "issues": issues,
    }


def _point_text(point: tuple[int, int] | None) -> str:
    return "—" if point is None else f"({point[0]}, {point[1]})"


def format_report(report: dict, *, single_session: bool) -> str:
    summary = report["summary"]
    verdict_counts = summary["verdict_counts"]
    lines = [
        f"采集目录 {report['captures_root']}",
        f"共 {summary['capture_sessions']} 轮  ·  已复核 {summary['reviewed_sessions']}  ·  "
        f"待复核 {summary['unreviewed_sessions']}  ·  复核无效 {summary['invalid_review_sessions']}",
        f"有效浮标点位 {summary['positive_labels']}  ·  " + "  ·  ".join(
            f"{title} {verdict_counts[verdict]}" for verdict, title in VERDICTS.items()
        ),
    ]
    if summary["image_sizes"]:
        sizes = "、".join(f"{size}（{count} 轮）" for size, count in summary["image_sizes"].items())
        lines.append(f"已复核截图尺寸 {sizes}")
    if not single_session and summary["time_groups"]:
        lines.append(f"\n共 {len(summary['time_groups'])} 个采集时间组")
        for group in summary["time_groups"]:
            lines.append(
                f"  {group['first_session']} 至 {group['last_session']}  "
                f"{group['count']} 轮，浮标点位 {group['positive_labels']}"
            )

    lines.append("\n标注详情")
    if not report["details"]:
        lines.append("  暂无有效标注")
    for detail in report["details"]:
        if detail["status"] == "reviewed":
            error = detail["pixel_error"]
            difference = "—" if error is None else f"{error:.2f} px"
            lines.append(
                f"  {detail['session']}  {VERDICTS[detail['verdict']]}  "
                f"实际 {_point_text(detail['actual_point'])}  首选 {_point_text(detail['predicted_point'])}  偏差 {difference}"
            )
        else:
            lines.append(f"  {detail['session']}  {STATUSES[detail['status']]}")
        if single_session:
            for key, title in (("screenshot", "原始截图"), ("preview", "分析预览"), ("review_path", "复核记录")):
                if detail.get(key):
                    lines.append(f"  {title} {detail[key]}")
    if len(report["details"]) < summary["reviewed_sessions"]:
        lines.append(f"  已显示最近 {len(report['details'])} 条，使用 --limit 0 查看全部")
    if report["issues"]:
        lines.append("\n复核读取问题")
        for issue in report["issues"]:
            lines.append(f"  {issue['review_path']}")
            lines.append(f"    {issue['message']}")
    return "\n".join(lines)
