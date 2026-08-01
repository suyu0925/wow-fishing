import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from wow_audio_collector.collector import Collector
from wow_audio_collector.config import RecorderConfig


class CollectorFeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.output: list[str] = []
        self.collector = Collector(
            config=RecorderConfig(),
            mode="fishing",
            device=SimpleNamespace(
                index=1,
                name="test-loopback",
                sample_rate=48_000,
                channels=2,
            ),
            output=self.output.append,
        )
        self.collector._overlay = Mock()
        self.collector._recorder = SimpleNamespace(
            is_recording=True,
            current_sample=32_000,
        )
        self.collector._session = Mock()
        self.collector._session.label.return_value = {"audio_time_s": 2.0}

    def test_positive_label_is_reported_on_screen(self) -> None:
        self.collector._record_label("positive")

        self.collector._overlay.show.assert_called_once_with(
            "已标记正样本  #1", "positive"
        )
        self.assertIn("已标记正样本 #1 @ 2.000s", self.output)

    def test_label_while_paused_shows_warning(self) -> None:
        self.collector._recorder.is_recording = False

        self.collector._record_label("hard_negative")

        self.collector._session.label.assert_not_called()
        self.collector._overlay.show.assert_called_once_with(
            "录音已暂停，本次标注未记录", "warning"
        )

    def test_normal_stop_finalizes_recording_session(self) -> None:
        recorder = Mock()
        recorder.failure = None
        recorder.current_sample = 16_000
        recorder.stats.return_value = {"peak_amplitude": 100}
        session = Mock()
        session.audio_directory = Path("audio")
        session.directory = Path("session")
        hotkeys = Mock()
        self.collector._stop_event.set()

        with (
            patch("wow_audio_collector.collector.AudioRecorder", return_value=recorder),
            patch(
                "wow_audio_collector.collector.RecordingSession.create",
                return_value=session,
            ),
            patch(
                "wow_audio_collector.collector.HotkeyController", return_value=hotkeys
            ),
        ):
            session_path = self.collector.run()

        self.assertEqual(Path("session"), session_path)
        recorder.stop.assert_called_once_with()
        session.control.assert_any_call("stop", 16_000)
        session.finalize.assert_called_once_with(
            status="completed",
            audio_stats={"peak_amplitude": 100},
            error=None,
        )
        session.close.assert_called_once_with()
        hotkeys.stop.assert_called_once_with()
        self.collector._overlay.stop.assert_called_once_with(linger_seconds=0.5)


if __name__ == "__main__":
    unittest.main()
