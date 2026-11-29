from __future__ import annotations

import json
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4

from PIL import Image


def _point(value: object, size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(value, list)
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

    def details(self) -> dict:
        files = sorted((self.analysis / "reviews").glob("*.json"))
        latest = json.loads(files[-1].read_text(encoding="utf-8")) if files else None
        return {
            "capture": self.screenshot.parent.name,
            "image_size": self.image_size,
            "predicted_point": self.predicted,
            "latest_review": latest,
        }

    def save(self, payload: object) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("请选择复核结果")
        verdict = payload.get("verdict")
        if verdict == "correct" and self.predicted is not None:
            truth = self.predicted
        elif verdict == "corrected":
            truth = _point(payload.get("point"), self.image_size)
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


class ReviewServer:
    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: Thread | None = None
        self._reviews: dict[str, Review] = {}

    def __enter__(self) -> ReviewServer:
        return self

    def __exit__(self, *exception: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            assert self._thread is not None
            self._thread.join()

    def open(self, analysis: Path) -> None:
        url = self.serve(analysis)
        print(f"复核页面 {url}", flush=True)
        webbrowser.open(url)

    def serve(self, analysis: Path) -> str:
        review = Review.load(analysis)
        if self._server is None:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
            self._thread = Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        token = uuid4().hex
        self._reviews[token] = review
        return f"http://127.0.0.1:{self._server.server_port}/{token}/"

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        reviews = self._reviews
        page = Path(__file__).with_name("review.html").read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def _target(self) -> tuple[Review | None, str]:
                if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                    return None, ""
                token, _, resource = self.path.lstrip("/").partition("/")
                return reviews.get(token), resource

            def _send(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: HTTPStatus, value: dict) -> None:
                self._send(status, "application/json", json.dumps(value).encode("utf-8"))

            def do_GET(self) -> None:
                review, resource = self._target()
                if review is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    if resource == "":
                        self._send(HTTPStatus.OK, "text/html; charset=utf-8", page)
                    elif resource == "after.png":
                        self._send(HTTPStatus.OK, "image/png", review.screenshot.read_bytes())
                    elif resource == "data":
                        self._json(HTTPStatus.OK, review.details())
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND)
                except OSError:
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "无法读取本轮复核文件"})

            def do_POST(self) -> None:
                review, resource = self._target()
                if review is None or resource != "feedback":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not (0 < length <= 1024) or self.headers.get_content_type() != "application/json":
                        raise ValueError("复核请求格式无效")
                    self.connection.settimeout(5)
                    payload = json.loads(self.rfile.read(length))
                    self._json(HTTPStatus.CREATED, review.save(payload))
                except json.JSONDecodeError:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "复核请求格式无效"})
                except ValueError as exc:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except OSError:
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "保存失败，请重试"})

        return Handler
