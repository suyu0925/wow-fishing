import csv
import hashlib
import io
import json
import tempfile
import unittest
import wave
from array import array
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from wow_audio_collector.cli import main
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

    def test_build_all_builds_completed_sessions_without_changing_raw_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            sessions_dir = root / "data" / "sessions"
            completed = sessions_dir / "completed"
            skipped = sessions_dir / "recording"
            for session_dir, status in ((completed, "completed"), (skipped, "recording")):
                audio_dir = session_dir / "audio"
                audio_dir.mkdir(parents=True)
                self._write_wave(audio_dir / "audio_0001.wav", [100] * 32_000)
                self._write_session(session_dir, "negative-only", status=status)
                (session_dir / "events.jsonl").write_text("", encoding="utf-8")
            before = self._tree_hash(sessions_dir)
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                result = main(["build-all", "--sessions-dir", str(sessions_dir)])

            dataset_dir = root / "data" / "dataset"
            first_dataset_hash = self._tree_hash(dataset_dir)
            with redirect_stdout(io.StringIO()):
                repeated_result = main(
                    ["build-all", "--sessions-dir", str(sessions_dir)]
                )

            self.assertEqual(0, result)
            self.assertEqual(0, repeated_result)
            self.assertEqual(before, self._tree_hash(sessions_dir))
            self.assertEqual(first_dataset_hash, self._tree_hash(dataset_dir))
            manifest = dataset_dir / "completed" / "manifest.csv"
            self.assertTrue(manifest.is_file())
            self.assertIn("成功 1, 跳过 1, 失败 0", stdout.getvalue())

    def test_build_all_reports_invalid_completed_session_after_other_builds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            sessions_dir = root / "sessions"
            valid = sessions_dir / "a-valid"
            invalid = sessions_dir / "b-invalid"
            for session_dir in (valid, invalid):
                (session_dir / "audio").mkdir(parents=True)
                self._write_session(session_dir, "negative-only", status="completed")
                (session_dir / "events.jsonl").write_text("", encoding="utf-8")
            self._write_wave(valid / "audio" / "audio_0001.wav", [100] * 32_000)
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                result = main(["build-all", "--sessions-dir", str(sessions_dir)])

            self.assertEqual(1, result)
            self.assertTrue((root / "dataset" / "a-valid" / "manifest.csv").is_file())
            self.assertIn("b-invalid", stderr.getvalue())

    def test_build_rejects_output_inside_raw_sessions_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            session_dir = root / "sessions" / "session-a"
            (session_dir / "audio").mkdir(parents=True)
            self._write_wave(session_dir / "audio" / "audio_0001.wav", [1] * 32_000)
            self._write_session(session_dir, "negative-only")
            (session_dir / "events.jsonl").write_text("", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "原始会话根目录"):
                build_dataset(session_dir, output_dir=root / "sessions" / "derived")

    @staticmethod
    def _write_wave(path: Path, samples: list[int]) -> None:
        pcm = array("h", samples).tobytes()
        with wave.open(str(path), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16_000)
            writer.writeframes(pcm)

    @staticmethod
    def _write_session(
        session_dir: Path, mode: str, status: str | None = None
    ) -> None:
        metadata = {
            "schema_version": 1,
            "session_id": session_dir.name,
            "mode": mode,
        }
        if status is not None:
            metadata["status"] = status
        (session_dir / "session.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    @staticmethod
    def _tree_hash(path: Path) -> str:
        digest = hashlib.sha256()
        for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
            digest.update(file_path.relative_to(path).as_posix().encode())
            digest.update(file_path.read_bytes())
        return digest.hexdigest()


if __name__ == "__main__":
    unittest.main()
