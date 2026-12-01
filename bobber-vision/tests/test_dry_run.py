import json
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from wow_bobber_vision.pickup_timing import PickupTiming


class DryRunTests(unittest.TestCase):
    def test_cast_remembers_one_bite_until_review_ends(self) -> None:
        saved = {"actual_point": [123, 50], "review_id": "review-1"}
        for record, update_first, finish_reason in (
            (saved, True, "bite_during_review"),
            (None, True, "bite_during_review"),
            (saved, False, "bite_during_review"),
        ):
            with self.subTest(record=record, update_first=update_first):
                timing = PickupTiming.__new__(PickupTiming)
                timing.pickup = Mock()
                timing.desktop = Mock()
                timing.overlay = Mock()
                timing._write = Mock()
                window = SimpleNamespace(bounds=(10, 20, 810, 620))
                timing.desktop.foreground_window.return_value = window
                timing.sample_rate = 16_000
                timing.timeout_ns = 20_000_000_000
                timing.scores = deque()
                timing.warned_silent = True
                timing.recorder = SimpleNamespace(current_sample=48_000, failure=None, stream_active=True)

                with patch("wow_bobber_vision.pickup_timing.time.monotonic_ns", return_value=2_000_000_000) as clock:
                    timing.begin("first", window, 32_000, 1_000_000_000, Path.cwd())
                    timing.start_review()
                    timing.recorder.current_sample = 52_800
                    timing.scores.extend([(47_000, 0.99, True), (49_600, 0.97, True), (51_200, 0.98, True)])
                    if update_first:
                        timing.update()
                        self.assertEqual(49_600, timing.round.review_bite_sample)
                        clock.return_value = 22_000_000_000
                        self.assertIsNone(timing.update())
                        self.assertFalse(timing.completed)

                    timing.review(record)
                    self.assertEqual(finish_reason, timing.last_finish_reason)
                    self.assertIsNone(timing.round)
                    timing.pickup.click.assert_not_called()
                    timing.pickup.cast.assert_not_called()
                    marks = [entry for entry in timing._write.call_args_list if entry.args == ("bite_during_review",)]
                    self.assertEqual(1, len(marks))
                    self.assertEqual(49_600, marks[0].kwargs["audio_sample"])

                    timing.begin("second", window, 52_800, 22_000_000_000, Path.cwd())
                    timing.start_review()
                    timing.review(saved)
                    self.assertEqual((123, 50), timing.round.point)
                    self.assertIsNone(timing.round.review_started_sample)
                    self.assertIsNone(timing.round.review_bite_sample)

    def test_pickup_is_current_fresh_and_once_per_round(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            simulation = PickupTiming.__new__(PickupTiming)
            simulation.pickup = None
            simulation.desktop = Mock()
            simulation.desktop.show_marker.return_value = True
            window = SimpleNamespace(bounds=(10, 20, 810, 620))
            simulation.desktop.foreground_window.return_value = window
            simulation.model = SimpleNamespace(metadata={"model_id": "fixture"})
            simulation.overlay = Mock()
            simulation.log_path = Path(directory) / "events.jsonl"
            simulation.sample_rate = 16_000
            simulation.window_samples = 32_000
            simulation.timeout_ns = 20_000_000_000
            simulation.scores = deque()
            simulation.warned_silent = True
            simulation.round = None
            simulation.recorder = SimpleNamespace(
                current_sample=33_600, failure=None, stream_active=True,
            )

            with patch("wow_bobber_vision.pickup_timing.time.monotonic_ns", return_value=2_000_000_000):
                simulation.begin("first", window, 3_200, 1_000_000_000, Path(directory))
                simulation.scores.append((35_200, 0.99, True))
                simulation.update()
                simulation.review({"actual_point": [123, 50], "review_id": "review-1"})
                simulation.recorder.current_sample = 44_800
                simulation.scores.extend([(35_200, 0.99, True), (43_200, 0.97, True),
                                          (44_800, 0.99, True)])
                simulation.update()
                simulation.mark_bite()
                simulation.finish("new_round")
                self.assertEqual("new_round", simulation.last_finish_reason)
                simulation.begin("second", window, 48_000, 2_000_000_000, Path(directory))
                self.assertFalse(simulation.completed)
                self.assertIsNone(simulation.last_finish_reason)
                simulation.review({"actual_point": [432, 90], "review_id": "review-2"})
                simulation.desktop.foreground_window.return_value = None
                simulation.scores.append((81_600, 0.99, True))
                self.assertEqual("window_changed", simulation.update())

            records = [json.loads(line) for line in simulation.log_path.read_text().splitlines()]
            pickups = [event for event in records if event["kind"] == "simulated_pickup"]
            self.assertEqual(1, len(pickups))
            self.assertEqual([123, 50], pickups[0]["point"])
            self.assertEqual(43_200, pickups[0]["audio_sample"])
            finished = [event for event in records if event["kind"] == "round_finished"]
            self.assertEqual(-100, finished[0]["relative_to_manual_ms"])
            self.assertFalse(finished[1]["simulated"])
