import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from wow_bobber_vision.review import ReviewServer


class ReviewTests(unittest.TestCase):
    def _analysis(self, root: Path, point: list[int] | None) -> Path:
        analysis = root / "analyses" / "test"
        analysis.mkdir(parents=True)
        Image.new("RGB", (64, 32)).save(root / "after_2.png")
        report = {
            "schema_version": 1,
            "image_size": [64, 32],
            "candidates": [{"point": point}] if point else [],
        }
        (analysis / "candidates.json").write_text(json.dumps(report), encoding="utf-8")
        return analysis

    def _feedback(self, url: str, verdict: str, point: list[int] | None = None) -> dict:
        request = Request(
            url + "feedback",
            data=json.dumps({"verdict": verdict, "point": point}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            self.assertEqual(response.status, 201)
            return json.load(response)

    def test_confirm_and_correct_append_distinct_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory, ReviewServer() as server:
            analysis = self._analysis(Path(directory), [14, 22])
            raw_files = [analysis / "candidates.json", Path(directory) / "after_2.png"]
            originals = [path.read_bytes() for path in raw_files]
            url = server.serve(analysis)
            with urlopen(url, timeout=5) as page:
                self.assertIn("识别正确", page.read().decode("utf-8"))
            self.assertEqual([14, 22], self._feedback(url, "correct")["actual_point"])
            corrected = self._feedback(url, "corrected", [63, 0])
            self.assertEqual([63, 0], corrected["actual_point"])
            self.assertEqual([14, 22], corrected["predicted_point"])
            self.assertEqual(2, len(list((analysis / "reviews").glob("*.json"))))
            with urlopen(url + "data", timeout=5) as response:
                self.assertEqual(corrected, json.load(response)["latest_review"])
            self.assertEqual(originals, [path.read_bytes() for path in raw_files])

    def test_missed_bobber_accepts_a_point_and_can_be_marked_absent(self) -> None:
        with tempfile.TemporaryDirectory() as directory, ReviewServer() as server:
            analysis = self._analysis(Path(directory), None)
            url = server.serve(analysis)
            for verdict, point in (("correct", None), ("corrected", [64, 2])):
                with self.assertRaises(HTTPError) as error:
                    self._feedback(url, verdict, point)
                self.assertEqual(error.exception.code, 400)
                error.exception.close()
            self.assertFalse((analysis / "reviews").exists())
            self.assertIsNone(self._feedback(url, "corrected", [22, 9])["predicted_point"])
            self.assertIsNone(self._feedback(url, "no_bobber")["actual_point"])
