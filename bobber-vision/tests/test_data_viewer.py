import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from wow_bobber_vision.data_viewer import format_report, inspect_data
from wow_bobber_vision.review import Review


class DataViewerTests(unittest.TestCase):
    def _session(self, root: Path, name: str, verdict: str | None) -> Path:
        session = root / name
        analysis = session / "analyses" / "analysis"
        analysis.mkdir(parents=True)
        Image.new("RGB", (64, 32)).save(session / "after_2.png")
        (session / "capture.json").write_text('{"schema_version": 1, "image_size": [64, 32]}', encoding="utf-8")
        (analysis / "candidates.json").write_text(json.dumps({
            "schema_version": 1,
            "image_size": [64, 32],
            "candidates": [{"point": [10, 10]}],
        }), encoding="utf-8")
        if verdict is not None:
            Review.load(analysis).save(verdict, (12, 10) if verdict == "corrected" else None)
        return session

    def test_summary_and_recent_details(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._session(root, "20261201T120000Z-a", "correct")
            self._session(root, "20261201T130000Z-b", "no_bobber")
            self._session(root, "20261201T140000Z-c", None)
            report = inspect_data(root, session=None, limit=1)
            self.assertEqual({"capture_sessions": 3, "reviewed_sessions": 2, "unreviewed_sessions": 1}, {
                key: report["summary"][key]
                for key in ("capture_sessions", "reviewed_sessions", "unreviewed_sessions")
            })
            self.assertEqual({"correct": 1, "corrected": 0, "no_bobber": 1}, report["summary"]["verdict_counts"])
            self.assertEqual(2, len(report["summary"]["time_groups"]))
            self.assertEqual(["20261201T130000Z-b"], [detail["session"] for detail in report["details"]])

    def test_session_detail_includes_paths_and_json_safe_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._session(root, "20261201T120000Z-a", "corrected")
            report = inspect_data(root, session="20261201T120000Z-a", limit=10)
            detail = report["details"][0]
            self.assertEqual(2.0, detail["pixel_error"])
            self.assertTrue(detail["review_path"].endswith(".json"))
            self.assertEqual({"64x32": 1}, json.loads(json.dumps(report))["summary"]["image_sizes"])
            self.assertIn(detail["screenshot"], format_report(report, single_session=True))

    def test_invalid_latest_review_is_reported_without_using_older_review(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = self._session(root, "20261201T120000Z-a", "correct")
            analysis = session / "analyses" / "other-analysis"
            (analysis / "reviews").mkdir(parents=True)
            (analysis / "candidates.json").write_bytes(
                (session / "analyses" / "analysis" / "candidates.json").read_bytes()
            )
            latest = analysis / "reviews" / "99991231T235959Z-invalid.json"
            latest.write_text("{", encoding="utf-8")
            self._session(root, "20261201T130000Z-b", "corrected")
            report = inspect_data(root, session=None, limit=0)
            self.assertEqual(1, report["summary"]["invalid_review_sessions"])
            self.assertEqual(1, report["summary"]["reviewed_sessions"])
            self.assertEqual(str(latest.resolve()), report["issues"][0]["review_path"])

    def test_negative_limit_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                inspect_data(Path(directory), session=None, limit=-1)

