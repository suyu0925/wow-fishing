from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from helpers import make_session, write_config
from wow_audio_training.config import TrainingConfigError, load_config
from wow_audio_training.data import audit_dataset


class ConfigAndAuditTests(unittest.TestCase):
    def test_config_resolves_paths_relative_to_file_and_rejects_unknown_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "sessions").mkdir()
            (root / "dataset").mkdir()
            path = write_config(root)
            config = load_config(path)
            self.assertEqual(root / "dataset", config.dataset_dir)
            value = json.loads(path.read_text(encoding="utf-8"))
            value["typo"] = True
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "未知字段"):
                load_config(path)
            path.write_text(
                '{"schema_version":1,"schema_version":1}', encoding="utf-8"
            )
            with self.assertRaisesRegex(TrainingConfigError, "重复字段"):
                load_config(path)

    def test_exclusions_require_unique_existing_session_and_reason(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(root, "one", "negative-only", verified_negative_count=1)
            path = write_config(
                root,
                [
                    {"session_id": "one", "reason": "坏数据"},
                    {"session_id": "one", "reason": "重复"},
                ],
            )
            with self.assertRaisesRegex(TrainingConfigError, "重复排除"):
                load_config(path)
            path = write_config(root, [{"session_id": "missing", "reason": "坏数据"}])
            with self.assertRaisesRegex(TrainingConfigError, "不存在"):
                load_config(path)

    def test_config_rejects_outputs_inside_raw_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "sessions").mkdir()
            (root / "dataset").mkdir()
            path = write_config(root)
            value = json.loads(path.read_text(encoding="utf-8"))
            value["output_dir"] = "sessions/artifacts"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "sessions_dir"):
                load_config(path)

    def test_audit_counts_samples_and_warns_for_empty_note(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(
                root,
                "fish",
                "fishing",
                positive_count=1,
                hard_negative_count=1,
                note="",
            )
            make_session(
                root, "negative", "negative-only", verified_negative_count=2
            )
            report = audit_dataset(load_config(write_config(root)))
            self.assertFalse(report.errors)
            self.assertEqual(
                {"positive": 1, "hard_negative": 1, "verified_negative": 2},
                report.counts,
            )
            self.assertIn("missing_note", [issue.code for issue in report.warnings])
            self.assertEqual(64, len(report.dataset_hash))

    def test_audit_detects_event_manifest_and_duplicate_audio_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(root, "fish", "fishing", positive_count=1)
            manifest = root / "dataset" / "fish" / "manifest.csv"
            with manifest.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                rows = list(reader)
                fields = reader.fieldnames
            rows[0]["event_id"] = "missing"
            with manifest.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            report = audit_dataset(load_config(write_config(root)))
            codes = [issue.code for issue in report.errors]
            self.assertIn("missing_event", codes)
            self.assertIn("event_not_in_manifest", codes)

            make_session(root, "negative", "negative-only", verified_negative_count=2)
            report = audit_dataset(load_config(write_config(root)))
            self.assertIn("duplicate_audio", [issue.code for issue in report.warnings])

    def test_audit_detects_missing_manifest_and_bad_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(root, "missing", "negative-only", verified_negative_count=1)
            (root / "dataset" / "missing" / "manifest.csv").unlink()
            report = audit_dataset(load_config(write_config(root)))
            self.assertIn("missing_manifest", [issue.code for issue in report.errors])

    def test_audit_checks_chunk_timeline_and_warns_on_dropped_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(root, "negative", "negative-only", verified_negative_count=1)
            session_json = root / "sessions" / "negative" / "session.json"
            value = json.loads(session_json.read_text(encoding="utf-8"))
            value["audio_stats"]["dropped_frames"] = 12
            session_json.write_text(json.dumps(value), encoding="utf-8")
            report = audit_dataset(load_config(write_config(root)))
            self.assertFalse(report.errors)
            self.assertIn(
                "dropped_audio_frames", [issue.code for issue in report.warnings]
            )

            value["audio_stats"]["chunks"][0]["start_sample"] = 1
            session_json.write_text(json.dumps(value), encoding="utf-8")
            report = audit_dataset(load_config(write_config(root)))
            self.assertIn("invalid_session", [issue.code for issue in report.errors])


if __name__ == "__main__":
    unittest.main()
