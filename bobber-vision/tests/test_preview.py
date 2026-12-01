import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from wow_bobber_vision.cli import _automatic_round, main
from wow_bobber_vision.vision import confirmed_landing, detect, search_region


class PreviewTests(unittest.TestCase):
    def test_live_output_defaults_to_module_artifacts_from_any_working_directory(self) -> None:
        artifacts = Path(__file__).resolve().parents[1] / "artifacts"
        with tempfile.TemporaryDirectory() as elsewhere, patch(
            "wow_bobber_vision.cli.Path.cwd", return_value=Path(elsewhere)
        ), patch("wow_bobber_vision.cli._capture") as capture:
            for command, logs in (("capture", None), ("dry-run", "dry-runs"), ("pickup", "pickups")):
                args = [command] if logs is None else [command, "--model", "example"]
                self.assertEqual(0, main(args))
                parsed, _ = capture.call_args.args
                self.assertEqual(artifacts / "captures", parsed.output)
                if logs is not None:
                    self.assertEqual(artifacts / logs, parsed.log_dir)

    def test_cast_rounds_defaults_to_one_and_accepts_zero_for_infinite_loop(self) -> None:
        with patch("wow_bobber_vision.cli._capture") as capture:
            self.assertEqual(0, main(["cast", "--cast-key", "middle", "--model", "example"]))
            parsed, _ = capture.call_args.args
            self.assertEqual(1, parsed.rounds)
            self.assertEqual(30, parsed.round_timeout)
            self.assertEqual(0, main([
                "cast", "--cast-key", "middle", "--rounds", "0", "--model", "example", "--round-timeout", "28",
            ]))
            parsed, _ = capture.call_args.args
            self.assertEqual(0, parsed.rounds)
            self.assertEqual(28, parsed.round_timeout)

    def test_cast_rejects_negative_rounds(self) -> None:
        with patch("sys.stderr"):
            self.assertEqual(1, main([
                "cast", "--cast-key", "middle", "--rounds", "-1", "--model", "example",
            ]))

    def test_cast_loads_default_directory_and_honors_explicit_template(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("wow_bobber_vision.cli._artifact_root", return_value=Path(directory)),
            patch("wow_bobber_vision.cli._capture") as capture,
        ):
            root = Path(directory)
            templates = root / "templates"
            templates.mkdir()
            legacy = root / "bobber-template.png"
            first = self.after[1][102:114, 249:263]
            second = first[:, :11]
            Image.fromarray(first).save(legacy)
            options = ["cast", "--cast-key", "middle", "--model", "example"]
            self.assertEqual(0, main(options))
            self.assertEqual(1, len(capture.call_args.args[1]))
            Image.fromarray(first).save(templates / "a.png")
            Image.fromarray(second).save(templates / "b.PNG")
            (templates / "notes.txt").write_text("ignored", encoding="utf-8")
            self.assertEqual(0, main(options))
            loaded = capture.call_args.args[1]
            self.assertEqual(2, len(loaded))
            np.testing.assert_array_equal(loaded[0], first)
            np.testing.assert_array_equal(loaded[1], second)
            self.assertEqual(0, main([*options, "--template", str(legacy)]))
            self.assertEqual(1, len(capture.call_args.args[1]))
            self.assertEqual(0, main([*options, "--template", str(templates)]))
            self.assertEqual(2, len(capture.call_args.args[1]))

    @unittest.skipUnless(sys.platform == "win32", "Win32 cast loop")
    def test_cast_restarts_only_after_success_or_recoverable_round_end(self) -> None:
        for rounds, first_result, expected_attempts in (
            (1, "timeout", 1),
            (2, "pickup_sent", 2),
            (2, "bite_during_review", 2),
            (2, "review_timeout", 2),
            (2, "no_bobber", 2),
            (2, "timeout", 2),
            (2, "landing_not_captured", 2),
            (0, "timeout", 2),
            (0, "window_changed", 1),
            (0, "review_skipped", 1),
            (0, "emergency_stop", 1),
        ):
            with (
                self.subTest(rounds=rounds, result=first_result),
                tempfile.TemporaryDirectory() as log_dir,
                patch("wow_bobber_vision.windows.WindowsCapture") as capture,
                patch("wow_bobber_vision.review_overlay.ReviewOverlay") as review,
                patch("wow_bobber_vision.windows_pickup.WindowsPickup") as pickup,
                patch("wow_bobber_vision.pickup_timing.PickupTiming") as timing,
                patch("wow_bobber_vision.cli._automatic_round") as cast_round,
            ):
                desktop = capture.return_value.__enter__.return_value
                desktop.next_hotkey.side_effect = [1, 1, None, None]
                window = object()
                baselines = [SimpleNamespace(window=window), SimpleNamespace(window=window)]
                desktop.capture_burst.side_effect = baselines
                stopped = pickup.return_value.__enter__.return_value.stopped
                stopped.is_set.return_value = False
                state = timing.return_value.__enter__.return_value
                state.completed = False
                state.update.return_value = None

                def finish_round(*args):
                    state.completed = True
                    state.last_finish_reason = first_result if cast_round.call_count == 1 else "pickup_sent"
                    stopped.is_set.return_value = first_result == "emergency_stop" or (
                        rounds == 0 and cast_round.call_count == 2
                    )

                cast_round.side_effect = finish_round
                overlay = review.return_value.__enter__.return_value
                actions = Mock()
                actions.attach_mock(desktop.capture_burst, "capture")
                actions.attach_mock(overlay.close, "close")
                actions.attach_mock(cast_round, "cast")
                self.assertEqual(0, main([
                    "cast", "--cast-key", "middle", "--rounds", str(rounds),
                    "--model", "example", "--log-dir", log_dir,
                ]))

                expected = ["capture", "cast"]
                if expected_attempts == 2:
                    expected.extend(["close", "capture", "cast"])
                    self.assertIs(baselines[1], cast_round.call_args.args[-2])
                self.assertEqual(expected, [event[0] for event in actions.mock_calls])
                if stopped.is_set.return_value:
                    state.finish.assert_called_once_with("emergency_stop")
                if expected_attempts == 2 and first_result != "pickup_sent":
                    state.loop_recovering.assert_called_once_with(first_result, 1)
                else:
                    state.loop_recovering.assert_not_called()

    def setUp(self) -> None:
        baseline = np.full((270, 480, 3), (34, 62, 82), dtype=np.uint8)
        self.before = [baseline.copy() for _ in range(3)]
        for frame, intensity in zip(self.before, [0, 65, 10], strict=True):
            frame[120:127, 200:210, 2] += intensity
        self.after = [baseline.copy() for _ in range(3)]
        for frame in self.after:
            frame[120:127, 200:210, 2] += 65
            frame[104:112, 251:261] = (205, 45, 32)
            frame[104:108, 255:258] = (245, 231, 201)
            frame[250:257, 30:42] = (245, 231, 201)
        self.roi = search_region(480, 270, None)

    def test_difference_ignores_background_motion_and_outside_roi(self) -> None:
        candidates, large_change = detect(self.before, self.after, self.roi)
        self.assertFalse(large_change)
        self.assertEqual([(251, 104, 261, 112)], [candidate.box for candidate in candidates])
        self.assertEqual((256, 108), candidates[0].point)

    def test_no_review_uses_the_preview_point_or_ends_the_round_without_a_candidate(self) -> None:
        detected, _ = detect(self.before, self.after, self.roi)
        for candidates, interrupted in ((detected, False), ([], False), (detected, True)):
            with self.subTest(candidates=candidates, interrupted=interrupted), tempfile.TemporaryDirectory() as directory, patch(
                "wow_bobber_vision.cli.time.monotonic_ns", side_effect=(0, 1, 2, 5_000_000_000)
            ), patch(
                "wow_bobber_vision.cli.locate_cnn", return_value=(candidates, False, None),
            ) as locate, patch(
                "wow_bobber_vision.cli._write_capture"
            ), patch(
                "wow_bobber_vision.cli._analyze", return_value=(Path(directory), candidates),
            ), patch("wow_bobber_vision.cli._offer_review") as review:
                args = SimpleNamespace(
                    output=Path(directory), roi=None, auto_vision=False, no_review=True, detector=Mock(),
                )
                window = object()
                before = SimpleNamespace(window=window, frames=self.before)
                desktop, timing, pickup, overlay = Mock(), Mock(sample=123), Mock(), Mock()
                timing.update.return_value = None
                pickup.stopped.is_set.return_value = False
                pickup.stopped.wait.return_value = interrupted

                def capture_after_wait(_titles):
                    pickup.stopped.wait.assert_called_once_with(1.0)
                    return SimpleNamespace(window=window, frames=self.after)

                desktop.capture_burst.side_effect = capture_after_wait
                _automatic_round(args, (), (), desktop, overlay, timing, pickup, before, 1)

                review.assert_not_called()
                if interrupted:
                    pickup.stopped.wait.assert_called_once_with(1.0)
                    desktop.capture_burst.assert_not_called()
                    locate.assert_not_called()
                    timing.arm.assert_not_called()
                    continue

                locate.assert_called_once()
                if candidates:
                    timing.locating_finished.assert_called_once_with("best_candidate")
                    timing.arm.assert_called_once_with(candidates[0].point, score=candidates[0].score)
                    timing.finish.assert_not_called()
                else:
                    timing.locating_finished.assert_called_once_with("no_bobber")
                    timing.finish.assert_called_once_with("no_bobber")
                    timing.arm.assert_not_called()

    def test_identical_frames_have_no_candidates(self) -> None:
        self.assertEqual(([], False), detect(self.before, self.before, self.roi))

    def test_large_scene_change_skips_difference(self) -> None:
        after = [np.full_like(frame, 245) for frame in self.after]
        self.assertEqual(([], True), detect(self.before, after, self.roi))

    def test_automatic_landing_requires_a_new_stable_and_unambiguous_template(self) -> None:
        template = self.after[1][102:114, 249:263].copy()

        def best(before: list[np.ndarray], after: list[np.ndarray]):
            candidates, changed = detect(before, after, self.roi, template)
            return confirmed_landing(before, after, self.roi, template, candidates, changed)

        self.assertEqual((256, 108), best(self.before, self.after).point)
        self.assertIsNone(best(self.after, self.after))
        self.assertIsNone(best(self.before, [self.before[0], self.after[1], self.before[2]]))
        doubled = [frame.copy() for frame in self.after]
        for frame in doubled:
            frame[82:94, 289:303] = template
        self.assertIsNone(best(self.before, doubled))

    def test_saved_capture_can_be_analyzed_with_template(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, frames in (("before", self.before), ("after", self.after)):
                for index, frame in enumerate(frames, start=1):
                    Image.fromarray(frame).save(root / f"{name}_{index}.png")
            (root / "capture.json").write_text(
                json.dumps({"schema_version": 1, "image_size": [480, 270]}),
                encoding="utf-8",
            )
            template_path = root / "template.png"
            Image.fromarray(self.after[1][102:114, 249:263]).save(template_path)
            options = ["analyze", "--session", str(root), "--template", str(template_path)]
            self.assertEqual(0, main(options))
            self.assertEqual(0, main(options))
            outputs = sorted((root / "analyses").glob("*/candidates.json"))
            self.assertEqual(2, len(outputs))
            for result in outputs:
                report = json.loads(result.read_text(encoding="utf-8"))
                candidates = report["candidates"]
                self.assertEqual(["template", "difference"], [c["method"] for c in candidates])
                self.assertEqual([256, 108], candidates[0]["point"])
                self.assertEqual("template.png", report["template_files"][candidates[0]["template_index"]])
                with Image.open(result.parent / "preview.png") as preview:
                    self.assertEqual((480, 270), preview.size)

    def test_multiple_templates_merge_the_same_position_and_keep_distinct_candidates(self) -> None:
        template = self.after[1][102:114, 249:263].copy()
        other = np.random.default_rng(2).integers(0, 256, (10, 12, 3), dtype=np.uint8)
        templates = (other, template, template.copy())
        candidates, changed = detect(self.before, self.after, self.roi, templates)
        self.assertEqual([1], [candidate.template_index for candidate in candidates if candidate.method == "template"])
        accepted = confirmed_landing(self.before, self.after, self.roi, templates, candidates, changed)
        self.assertIsNotNone(accepted)
        self.assertEqual((256, 108), accepted.point)

        ambiguous = [frame.copy() for frame in self.after]
        for frame in ambiguous:
            frame[82:92, 289:301] = other
        candidates, changed = detect(self.before, ambiguous, self.roi, templates)
        self.assertEqual(2, sum(candidate.method == "template" for candidate in candidates))
        self.assertIsNone(confirmed_landing(self.before, ambiguous, self.roi, templates, candidates, changed))
