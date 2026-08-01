from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from helpers import load_test_config, make_session
from wow_audio_training.data import audit_dataset
from wow_audio_training.splitting import SplitError, create_split, load_split


class SplittingTests(unittest.TestCase):
    def test_split_is_deterministic_session_level_and_non_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(3):
                make_session(
                    root,
                    f"fish-{index}",
                    "fishing",
                    positive_count=index + 1,
                    hard_negative_count=1,
                )
                make_session(
                    root,
                    f"negative-{index}",
                    "negative-only",
                    verified_negative_count=2,
                )
            config = load_test_config(root)
            report = audit_dataset(config)
            first = create_split(config, report, "first")
            second = create_split(config, report, "second")
            self.assertEqual(first.assignments, second.assignments)
            self.assertEqual(set(report.sessions), set(first.assignments))
            for group in ("train", "validation", "test"):
                self.assertTrue(first.session_ids(group))
            with self.assertRaisesRegex(SplitError, "不会覆盖"):
                create_split(config, report, "first")

    def test_old_split_ignores_new_sessions_but_rejects_changed_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(3):
                make_session(root, f"fish-{index}", "fishing", positive_count=1)
                make_session(
                    root,
                    f"negative-{index}",
                    "negative-only",
                    verified_negative_count=1,
                )
            config = load_test_config(root)
            plan = create_split(config, audit_dataset(config), "stable")
            make_session(root, "new-negative", "negative-only", verified_negative_count=1)
            report = audit_dataset(config)
            loaded = load_split(plan.path, report)
            self.assertNotIn("new-negative", loaded.assignments)
            split_value = json.loads(plan.path.read_text(encoding="utf-8"))
            original_hash = split_value["dataset_hash"]
            split_value["dataset_hash"] = "0" * 64
            plan.path.write_text(json.dumps(split_value), encoding="utf-8")
            with self.assertRaisesRegex(SplitError, "dataset_hash 不匹配"):
                load_split(plan.path, report)
            split_value["dataset_hash"] = original_hash
            plan.path.write_text(json.dumps(split_value), encoding="utf-8")

            session_json = root / "sessions" / "fish-0" / "session.json"
            value = json.loads(session_json.read_text(encoding="utf-8"))
            value["note"] = "改变快照"
            session_json.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(SplitError, "快照不一致"):
                load_split(plan.path, audit_dataset(config))

    def test_insufficient_coverage_has_actionable_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_session(root, "fish-0", "fishing", positive_count=1)
            make_session(root, "fish-1", "fishing", positive_count=1)
            make_session(
                root, "negative-0", "negative-only", verified_negative_count=1
            )
            config = load_test_config(root)
            with self.assertRaisesRegex(
                SplitError, "当前分别为 2 和 1"
            ):
                create_split(config, audit_dataset(config), "formal")


if __name__ == "__main__":
    unittest.main()
