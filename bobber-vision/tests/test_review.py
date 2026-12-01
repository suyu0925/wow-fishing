import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from wow_bobber_vision.review import Review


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

    def test_confirm_and_correct_append_distinct_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            analysis = self._analysis(Path(directory), [14, 22])
            raw_files = [analysis / "candidates.json", Path(directory) / "after_2.png"]
            originals = [path.read_bytes() for path in raw_files]
            review = Review.load(analysis)
            self.assertEqual((14, 22), review.save("correct")["actual_point"])
            corrected = review.save("corrected", (63, 0))
            self.assertEqual((63, 0), corrected["actual_point"])
            self.assertEqual((14, 22), corrected["predicted_point"])
            self.assertEqual(2, len(list((analysis / "reviews").glob("*.json"))))
            self.assertEqual(json.loads(json.dumps(corrected)), review.latest())
            self.assertEqual(originals, [path.read_bytes() for path in raw_files])

    def test_missed_bobber_accepts_a_point_and_can_be_marked_absent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            analysis = self._analysis(Path(directory), None)
            review = Review.load(analysis)
            for verdict, point in (("correct", None), ("corrected", (64, 2))):
                with self.assertRaises(ValueError):
                    review.save(verdict, point)
            self.assertFalse((analysis / "reviews").exists())
            self.assertIsNone(review.save("corrected", (22, 9))["predicted_point"])
            self.assertIsNone(review.save("no_bobber")["actual_point"])

    def test_native_review_click_maps_to_the_original_image(self) -> None:
        import sys

        if sys.platform != "win32":
            self.skipTest("Windows review overlay")
        from wow_bobber_vision.review_overlay import ReviewOverlay
        from wow_bobber_vision.windows import GameWindow, WindowsCapture

        with tempfile.TemporaryDirectory() as directory, WindowsCapture() as desktop:
            review = Review.load(self._analysis(Path(directory), None))
            window = GameWindow(1, "Fixture", (-2560, 0, 0, 1440), 144)
            with ReviewOverlay(desktop) as overlay, patch.object(
                desktop, "foreground_window", return_value=window
            ):
                def click(x: int, y: int) -> None:
                    packed = (y << 16) | x
                    overlay._dispatch(overlay.handle, 0x0201, 0, packed)
                    overlay._dispatch(overlay.handle, 0x0202, 0, packed)
                    overlay.update()

                self.assertTrue(overlay.show(review, window))
                self.assertNotIn("correct", overlay.buttons)
                x, y, _, _ = overlay.buttons["fix"]
                click(x + 3, y + 3)
                self.assertNotIn("save", overlay.buttons)
                self.assertIsNotNone(overlay.view)
                click(*overlay.view.view_point((22, 9)))
                x, y, _, _ = overlay.buttons["save"]
                click(x + 3, y + 3)
                self.assertIsNone(overlay.handle)
                self.assertEqual([22, 9], review.latest()["actual_point"])

                self.assertTrue(overlay.show(review, window))
                with patch.object(desktop, "foreground_window", return_value=None):
                    overlay.update()
                self.assertIsNone(overlay.handle)
                self.assertEqual(1, len(list((review.analysis / "reviews").glob("*.json"))))

    def test_live_review_skips_after_five_seconds_without_interaction(self) -> None:
        import sys
        from unittest.mock import Mock

        if sys.platform != "win32":
            self.skipTest("Windows review overlay")
        from wow_bobber_vision.review_overlay import ReviewOverlay
        from wow_bobber_vision.windows import GameWindow, WindowsCapture

        on_review, on_timeout = Mock(), Mock()
        with tempfile.TemporaryDirectory() as directory, WindowsCapture() as desktop:
            review = Review.load(self._analysis(Path(directory), None))
            window = GameWindow(1, "Fixture", (0, 0, 640, 480), 96)
            with ReviewOverlay(desktop, on_review=on_review, on_timeout=on_timeout) as overlay, patch.object(
                desktop, "foreground_window", return_value=window
            ), patch("wow_bobber_vision.review_overlay.time.monotonic_ns", return_value=0) as clock:
                self.assertTrue(overlay.show(review, window))
                clock.return_value = 4_000_000_000
                overlay.update()
                self.assertIsNotNone(overlay.handle)
                overlay._click("fix", 0, 0)
                clock.return_value = 5_000_000_000
                overlay.update()
                self.assertIsNotNone(overlay.handle)
                clock.return_value = 9_000_000_000
                overlay.update()
                overlay.update()
                self.assertIsNone(overlay.handle)
                self.assertIsNone(review.latest())
                on_review.assert_not_called()
                on_timeout.assert_called_once_with()
