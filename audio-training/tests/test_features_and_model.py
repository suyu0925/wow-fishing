from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import sine, write_wav
from wow_audio_training.features import (
    FEATURE_SIZE,
    extract_sliding_features,
    extract_window_features,
)
from wow_audio_training.model import NumpyBiteModel, write_model
from wow_audio_training.training import score_wav


class FeatureAndModelTests(unittest.TestCase):
    def test_feature_golden_vectors(self) -> None:
        silence = extract_window_features(np.zeros(32_000, dtype=np.int16))
        self.assertEqual((FEATURE_SIZE,), silence.shape)
        np.testing.assert_allclose(silence[:64], np.log(1e-10), atol=1e-12)
        np.testing.assert_allclose(silence[64:128], 0.0, atol=1e-12)
        np.testing.assert_allclose(silence[128:], np.log(1e-10), atol=1e-12)

        tone = extract_window_features(sine(1_000.0))
        np.testing.assert_allclose(
            tone[[0, 20, 40, 63, 64, 84, 128, 148]],
            [6.7631949, 25.4964539, 2.8848070, 2.2701080,
             0.0, 0.0, 6.7631949, 25.4964539],
            atol=1e-6,
        )

        fixed_pcm = (
            (np.arange(32_000, dtype=np.int64) * 1_103_515_245 + 12_345)
            % 65_536
            - 32_768
        ).astype(np.int16)
        fixed = extract_window_features(fixed_pcm)
        np.testing.assert_allclose(
            fixed[[0, 1, 20, 63, 64, 80, 127, 128, 150, 191]],
            [20.7226525, 20.9297490, 22.0810564, 26.1211342, 0.4408665,
             0.2009785, 0.0158746, 21.0329796, 24.3532808, 26.1347140],
            atol=1e-6,
        )

    def test_sliding_features_match_individual_windows(self) -> None:
        pcm = np.concatenate((sine(300.0), sine(900.0)[:1_600]))
        starts, features = extract_sliding_features(pcm)
        self.assertEqual([0, 1_600], starts.tolist())
        for start, feature in zip(starts, features, strict=True):
            np.testing.assert_allclose(
                feature,
                extract_window_features(pcm[start : start + 32_000]),
                atol=1e-12,
            )

    def test_export_load_and_long_wav_score(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mean = np.linspace(-1.0, 1.0, FEATURE_SIZE)
            scale = np.linspace(1.0, 2.0, FEATURE_SIZE)
            coefficients = np.linspace(-0.1, 0.1, FEATURE_SIZE)
            write_model(
                root / "model",
                model_id="test-model",
                mean=mean,
                scale=scale,
                coefficients=coefficients,
                intercept=0.25,
                threshold=0.7,
                dataset_hash="a" * 64,
                metrics={},
                development_only=True,
            )
            model = NumpyBiteModel.load(root / "model")
            features = extract_window_features(sine(500.0))
            expected = 1.0 / (
                1.0 + np.exp(-(((features - mean) / scale) @ coefficients + 0.25))
            )
            self.assertAlmostEqual(float(expected), model.score_features(features), places=12)

            wav = root / "long.wav"
            write_wav(wav, np.concatenate((sine(500.0), sine(700.0)[:1_600])))
            result = score_wav(root / "model", wav)
            self.assertEqual(2, result["window_count"])


if __name__ == "__main__":
    unittest.main()
