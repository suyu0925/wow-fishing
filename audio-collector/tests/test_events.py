import json
import tempfile
import unittest
from pathlib import Path

from wow_audio_collector.events import EventLog, read_active_labels


class EventLogTests(unittest.TestCase):
    def test_undo_removes_latest_active_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "events.jsonl"
            event_log = EventLog(path, sample_rate=16_000)
            first = event_log.append_label("positive", 16_000, 1)
            second = event_log.append_label("hard_negative", 32_000, 2)
            target = event_log.undo_last_label(33_000, 3)
            event_log.close()

            self.assertEqual(target, second["event_id"])
            active = read_active_labels(path)
            self.assertEqual([first["event_id"]], [event["event_id"] for event in active])
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual("undo", records[-1]["kind"])


if __name__ == "__main__":
    unittest.main()

