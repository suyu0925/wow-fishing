from __future__ import annotations

import json
import tempfile
import webbrowser
from importlib.resources import files
from pathlib import Path
from urllib.parse import quote

from .data_viewer import VERDICTS, inspect_data


def open_data_viewer(root: Path, *, session: str | None = None) -> None:
    report = inspect_data(root, session=None, limit=0)
    if session is not None and not any(row["session"] == session for row in report["details"]):
        raise ValueError(f"找不到已标注采集轮次：{session}")
    for row in report["details"]:
        for field in ("screenshot", "preview", "review_path"):
            if row.get(field):
                row[field] = "file:///" + quote(str(Path(row[field]).resolve()).replace("\\", "/"), safe="/:")
    data = json.dumps({
        "report": report,
        "initial_session": session,
        "verdicts": VERDICTS,
    }, ensure_ascii=False).replace("<", "\\u003c")
    template = files("wow_bobber_vision").joinpath("data_viewer.html").read_text(encoding="utf-8")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".html", prefix="wow-bobber-data-", delete=False,
    ) as handle:
        handle.write(template.replace("__VIEWER_DATA__", data, 1))
        page = Path(handle.name)
    if webbrowser.open(page.as_uri()):
        print(f"训练数据查看器 {page}", flush=True)
    else:
        print(f"请在浏览器中打开训练数据查看器 {page}", flush=True)
