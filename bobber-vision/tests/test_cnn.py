import unittest
from unittest.mock import patch

import numpy as np

from wow_bobber_vision.cli import main
from wow_bobber_vision.cnn import BobberCNN, locate_cnn
from wow_bobber_vision.vision import Candidate


class BobberCNNTests(unittest.TestCase):
    def setUp(self):
        self.model = BobberCNN.__new__(BobberCNN)
        self.model.threshold = 0.75
        self.roi = (16, 24, 160, 168)
        self.frames = [np.zeros((180, 200, 3), dtype=np.uint8) for _ in range(3)]
        self.strong = Candidate("cnn", (38, 50, 60, 72), (49, 61), 0.91)
        self.other = Candidate("cnn", (104, 110, 126, 132), (115, 121), 0.87)

    def test_new_point_can_survive_one_occluded_frame(self):
        with patch.object(self.model, "_scan", return_value=[self.strong]), patch.object(
            self.model, "_near_scores", return_value=[0.1, 0.2, 0.1, 0.02, 0.8],
        ):
            candidates, changed, accepted = locate_cnn(self.model, self.frames, self.frames, self.roi)
        self.assertEqual([self.strong], candidates)
        self.assertFalse(changed)
        self.assertEqual(self.strong, accepted)

    def test_static_peak_does_not_block_a_new_bobber(self):
        with patch.object(self.model, "_scan", return_value=[self.strong, self.other]), patch.object(
            self.model, "_near_scores", side_effect=[[0.8, 0.8, 0.9, 0.8, 0.9], [0.02, 0.1, 0.05, 0.7, 0.75]],
        ):
            candidates, accepted = self.model.locate(self.frames, self.frames, self.roi, None)
        self.assertEqual([self.other, self.strong], candidates)
        self.assertEqual(self.other, accepted)

    def test_ambiguous_peaks_require_review(self):
        with patch.object(self.model, "_scan", return_value=[self.strong, self.other]), patch.object(
            self.model, "_near_scores", return_value=[0.05, 0.05, 0.05, 0.8, 0.8],
        ):
            _, accepted = self.model.locate(self.frames, self.frames, self.roi, None)
        self.assertIsNone(accepted)

    def test_large_camera_change_keeps_preview_and_disables_auto_confirmation(self):
        after = [np.full_like(frame, 255) for frame in self.frames]
        with patch.object(self.model, "locate", return_value=([self.strong], self.strong)):
            candidates, changed, accepted = locate_cnn(self.model, self.frames, after, self.roi)
        self.assertEqual([self.strong], candidates)
        self.assertTrue(changed)
        self.assertIsNone(accepted)

    def test_cli_cast_requires_explicit_cnn_model_for_auto_vision(self):
        options = ["cast", "--model", "audio", "--cast-key", "middle", "--auto-vision"]
        with patch("sys.stderr"):
            self.assertEqual(1, main(options))
        with patch("wow_bobber_vision.cli.BobberCNN", return_value=self.model), patch(
            "wow_bobber_vision.cli._capture"
        ) as capture:
            self.assertEqual(0, main([*options, "--vision-model", "vision"]))
            args, templates = capture.call_args.args
            self.assertIs(self.model, args.detector)
            self.assertTrue(args.auto_vision)
            self.assertEqual((), templates)
