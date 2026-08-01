from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import load_test_config, make_session
from wow_audio_training.data import audit_dataset
from wow_audio_training.model import NumpyBiteModel
from wow_audio_training.training import (
    TrainingError,
    _sample_weights,
    _zero_false_positive_threshold,
    run_training,
)


class TrainingTests(unittest.TestCase):
    def test_development_training_is_deterministic_and_exported_model_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(
                root,
                "fish",
                "fishing",
                positive_count=2,
                hard_negative_count=1,
            )
            make_session(
                root, "negative", "negative-only", verified_negative_count=2
            )
            config = load_test_config(root)
            first = run_training(config, development=True)
            second = run_training(config, development=True)
            self.assertEqual(first.model_id, second.model_id)
            self.assertTrue(first.development_only)
            self.assertEqual(
                0,
                first.metrics["groups"]["train"]["confusion_matrix"]["fp"],
            )
            metadata = NumpyBiteModel.load(first.model_dir).metadata
            self.assertTrue(metadata["development_only"])
            self.assertFalse(metadata["production_ready"])
            replay = json.loads(
                (first.run_dir / "replay_metrics.json").read_text(encoding="utf-8")
            )
            self.assertFalse(replay["offset_is_physical_detection_latency"])
            negative_replay = replay["sessions"]["negative"]
            self.assertIn("above_threshold_windows", negative_replay)
            self.assertIn("above_threshold_windows_per_hour", negative_replay)
            positive_events = replay["sessions"]["fish"]["positive_markers"]
            self.assertEqual(2, len(positive_events))
            for event in positive_events:
                offset = event["first_hit_offset_s"]
                self.assertTrue(offset is None or -0.5 <= offset <= 0.5)

    def test_weighting_equalizes_classes_after_session_weighting(self) -> None:
        targets = np.asarray([1, 1, 0, 0, 0, 0])
        sessions = np.asarray(["short", "short", "long", "long", "long", "long"])
        weights = _sample_weights(targets, sessions)
        self.assertAlmostEqual(weights[targets == 0].sum(), weights[targets == 1].sum())
        self.assertAlmostEqual(float(targets.size), weights.sum())

    def test_zero_false_positive_threshold_is_strict(self) -> None:
        targets = np.asarray([0, 0, 1])
        probabilities = np.asarray([0.2, 0.8, 0.9])
        threshold = _zero_false_positive_threshold(targets, probabilities, "validation")
        self.assertGreater(threshold, 0.8)
        self.assertEqual(np.nextafter(0.8, np.inf), threshold)

    def test_formal_export_fails_when_validation_recall_is_zero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assignments = {}
            for group_index, group in enumerate(("train", "validation", "test")):
                fish_id = f"fish-{group_index}"
                negative_id = f"negative-{group_index}"
                make_session(root, fish_id, "fishing", positive_count=1)
                make_session(
                    root,
                    negative_id,
                    "negative-only",
                    verified_negative_count=1,
                )
                assignments[fish_id] = group
                assignments[negative_id] = group
            config = load_test_config(root)
            report = audit_dataset(config)

            # Make validation positives indistinguishable from its negative clip.
            positive = root / "dataset" / "fish-1" / "clips" / "positive" / "positive-0.wav"
            negative = (
                root
                / "dataset"
                / "negative-1"
                / "clips"
                / "verified_negative"
                / "auto_000001.wav"
            )
            positive.write_bytes(negative.read_bytes())
            report = audit_dataset(config)
            hashes = {session_id: report.session_hashes[session_id] for session_id in assignments}
            digest = hashlib.sha256()
            for session_id, value in sorted(hashes.items()):
                digest.update(session_id.encode("utf-8"))
                digest.update(b"\0")
                digest.update(value.encode("ascii"))
                digest.update(b"\0")
            split = root / "formal.json"
            split.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dataset_hash": digest.hexdigest(),
                        "seed": 42,
                        "ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
                        "assignments": assignments,
                        "session_hashes": hashes,
                        "stats": {},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(TrainingError, "召回率为 0"):
                run_training(config, split_path=split)


if __name__ == "__main__":
    unittest.main()
