import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

from wow_bobber_vision.cli import main
from wow_bobber_vision.vision import detect, search_region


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

    def test_identical_frames_have_no_candidates(self) -> None:
        self.assertEqual(([], False), detect(self.before, self.before, self.roi))

    def test_large_scene_change_skips_difference(self) -> None:
        after = [np.full_like(frame, 245) for frame in self.after]
        self.assertEqual(([], True), detect(self.before, after, self.roi))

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
                with Image.open(result.parent / "preview.png") as preview:
                    self.assertEqual((480, 270), preview.size)
