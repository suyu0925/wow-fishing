import csv
import json
import tempfile
import unittest
import wave
from array import array
from pathlib import Path

from wow_audio_collector.dataset import build_dataset


class DatasetBuilderTests(unittest.TestCase):
    def test_manual_clip_can_cross_wave_chunk_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            session_dir = Path(temporary_directory) / "data" / "sessions" / "session-a"
            audio_dir = session_dir / "audio"
            audio_dir.mkdir(parents=True)
            self._write_wave(audio_dir / "audio_0001.wav", [100] * 32_000)
            self._write_wave(audio_dir / "audio_0002.wav", [200] * 32_000)
            self._write_session(session_dir, "fishing")
            event = {
                "kind": "label",
                "event_id": "positive-event",
                "label": "positive",
                "sample": 32_000,
            }
            (session_dir / "events.jsonl").write_text(
                json.dumps(event) + "\n", encoding="utf-8"
            )

            summary = build_dataset(session_dir)
            clip_path = summary.dataset_dir / "clips" / "positive" / "positive_positive-eve.wav"
            with wave.open(str(clip_path), "rb") as reader:
                samples = array("h", reader.readframes(reader.getnframes()))

            self.assertEqual(32_000, len(samples))
            self.assertEqual([100] * 24_000, samples[:24_000].tolist())
            self.assertEqual([200] * 8_000, samples[24_000:].tolist())
            self.assertEqual({"positive": 1}, summary.counts)

    def test_custom_output_keeps_original_session_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            session_dir = root / "data" / "sessions" / "session-original"
            audio_dir = session_dir / "audio"
            audio_dir.mkdir(parents=True)
            self._write_wave(audio_dir / "audio_0001.wav", [100] * 32_000)
            self._write_session(session_dir, "fishing")
            event = {
                "kind": "label",
                "event_id": "positive-event",
                "label": "positive",
                "sample": 16_000,
            }
            (session_dir / "events.jsonl").write_text(
                json.dumps(event) + "\n", encoding="utf-8"
            )

            summary = build_dataset(session_dir, output_dir=root / "custom-output")

            with summary.manifest_path.open(encoding="utf-8-sig", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual("session-original", row["session_id"])

    def test_negative_only_mode_skips_windows_near_manual_event(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            session_dir = Path(temporary_directory) / "data" / "sessions" / "session-b"
            audio_dir = session_dir / "audio"
            audio_dir.mkdir(parents=True)
            self._write_wave(audio_dir / "audio_0001.wav", [50] * 160_000)
            self._write_session(session_dir, "negative-only")
            event = {
                "kind": "label",
                "event_id": "unexpected-positive",
                "label": "positive",
                "sample": 80_000,
            }
            (session_dir / "events.jsonl").write_text(
                json.dumps(event) + "\n", encoding="utf-8"
            )

            summary = build_dataset(session_dir)

            self.assertEqual(1, summary.counts["positive"])
            self.assertEqual(2, summary.counts["verified_negative"])
            with summary.manifest_path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(3, len(rows))

    def test_manual_labels_are_rejected_for_silent_session(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            session_dir = Path(temporary_directory) / "data" / "sessions" / "session-c"
            audio_dir = session_dir / "audio"
            audio_dir.mkdir(parents=True)
            self._write_wave(audio_dir / "audio_0001.wav", [0] * 32_000)
            metadata = {
                "schema_version": 1,
                "session_id": session_dir.name,
                "mode": "fishing",
                "audio_stats": {"peak_amplitude": 0},
            }
            (session_dir / "session.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            event = {
                "kind": "label",
                "event_id": "silent-positive",
                "label": "positive",
                "sample": 16_000,
            }
            (session_dir / "events.jsonl").write_text(
                json.dumps(event) + "\n", encoding="utf-8"
            )

            with self.assertRaisesRegex(RuntimeError, "没有捕获到任何非静音音频"):
                build_dataset(session_dir)

    @staticmethod
    def _write_wave(path: Path, samples: list[int]) -> None:
        pcm = array("h", samples).tobytes()
        with wave.open(str(path), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16_000)
            writer.writeframes(pcm)

    @staticmethod
    def _write_session(session_dir: Path, mode: str) -> None:
        metadata = {
            "schema_version": 1,
            "session_id": session_dir.name,
            "mode": mode,
        }
        (session_dir / "session.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )


if __name__ == "__main__":
    unittest.main()
