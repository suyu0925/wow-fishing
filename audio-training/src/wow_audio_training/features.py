from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 32_000
SLIDING_HOP_SAMPLES = 1_600
FRAME_SAMPLES = 400
HOP_SAMPLES = 160
FFT_SIZE = 512
MEL_BANDS = 64
MIN_HZ = 50.0
MAX_HZ = 7_600.0
FEATURE_SIZE = MEL_BANDS * 3
LOG_FLOOR = 1e-10


def read_pcm16_wav(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as reader:
            if (
                reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or reader.getframerate() != SAMPLE_RATE
            ):
                raise ValueError(
                    f"WAV 必须是 {SAMPLE_RATE} Hz 单声道 16-bit PCM: {path}"
                )
            data = reader.readframes(reader.getnframes())
    except (OSError, wave.Error) as exc:
        raise ValueError(f"无法读取 WAV {path}: {exc}") from exc
    return np.frombuffer(data, dtype="<i2").copy()


def read_session_pcm(audio_files: tuple[Path, ...]) -> np.ndarray:
    parts = [read_pcm16_wav(path) for path in audio_files]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int16)


def extract_window_features(int16_pcm: np.ndarray) -> np.ndarray:
    pcm = _validate_pcm(int16_pcm)
    if pcm.size != WINDOW_SAMPLES:
        raise ValueError(f"模型窗口必须包含 {WINDOW_SAMPLES} 个采样")
    return _extract_batch(pcm.reshape(1, -1))[0]


def extract_sliding_features(
    int16_pcm: np.ndarray,
    hop_samples: int = SLIDING_HOP_SAMPLES,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    pcm = _validate_pcm(int16_pcm)
    if isinstance(hop_samples, bool) or not isinstance(hop_samples, int) or hop_samples <= 0:
        raise ValueError("滑窗步长必须是正整数")
    if hop_samples % HOP_SAMPLES != 0:
        raise ValueError(f"滑窗步长必须是 {HOP_SAMPLES} 的整数倍")
    if pcm.size < WINDOW_SAMPLES:
        raise ValueError(f"WAV 少于一个 {WINDOW_SAMPLES / SAMPLE_RATE:g} 秒窗口")
    starts = np.arange(0, pcm.size - WINDOW_SAMPLES + 1, hop_samples, dtype=np.int64)
    features = np.empty((starts.size, FEATURE_SIZE), dtype=np.float64)

    # A model window contains 198 aligned STFT frames. Compute each raw frame once,
    # then apply the exact per-window DC correction in the power domain.
    floating = pcm.astype(np.float64)
    frame_count = (pcm.size - FRAME_SAMPLES) // HOP_SAMPLES + 1
    mel_power = np.empty((frame_count, MEL_BANDS), dtype=np.float64)
    mel_cross = np.empty_like(mel_power)
    window = np.hanning(FRAME_SAMPLES)
    window_fft = np.fft.rfft(window, n=FFT_SIZE)
    filters = _mel_filterbank()
    frame_batch_size = 4_096
    for frame_offset in range(0, frame_count, frame_batch_size):
        frame_end = min(frame_count, frame_offset + frame_batch_size)
        sample_start = frame_offset * HOP_SAMPLES
        sample_end = (frame_end - 1) * HOP_SAMPLES + FRAME_SAMPLES
        frames = np.lib.stride_tricks.sliding_window_view(
            floating[sample_start:sample_end], FRAME_SAMPLES
        )[::HOP_SAMPLES]
        spectrum = np.fft.rfft(frames * window[None, :], n=FFT_SIZE, axis=1)
        mel_power[frame_offset:frame_end] = (
            spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
        ) @ filters.T
        mel_cross[frame_offset:frame_end] = (
            spectrum.real * window_fft.real + spectrum.imag * window_fft.imag
        ) @ filters.T
    window_mel_power = (
        window_fft.real * window_fft.real + window_fft.imag * window_fft.imag
    ) @ filters.T
    prefix = np.concatenate(([0.0], np.cumsum(floating, dtype=np.float64)))
    means = (prefix[starts + WINDOW_SAMPLES] - prefix[starts]) / WINDOW_SAMPLES
    frames_per_window = (WINDOW_SAMPLES - FRAME_SAMPLES) // HOP_SAMPLES + 1
    within_window = np.arange(frames_per_window, dtype=np.int64)
    for offset in range(0, starts.size, batch_size):
        batch_starts = starts[offset : offset + batch_size]
        frame_indices = batch_starts[:, None] // HOP_SAMPLES + within_window[None, :]
        batch_means = means[offset : offset + len(batch_starts), None, None]
        corrected_power = (
            mel_power[frame_indices]
            - 2.0 * batch_means * mel_cross[frame_indices]
            + batch_means * batch_means * window_mel_power[None, None, :]
        )
        features[offset : offset + len(batch_starts)] = _pool_log_mel(
            corrected_power
        )
    return starts, features


def feature_contract() -> dict[str, object]:
    return {
        "name": "log_mel_summary_v1",
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "remove_dc": True,
        "frame_samples": FRAME_SAMPLES,
        "frame_window": "numpy_hanning",
        "hop_samples": HOP_SAMPLES,
        "fft_size": FFT_SIZE,
        "fft_normalization": "none",
        "spectrum": "power",
        "mel_scale": "HTK",
        "mel_filter_shape": "linear_triangular",
        "mel_filter_normalization": "none",
        "mel_bands": MEL_BANDS,
        "min_hz": MIN_HZ,
        "max_hz": MAX_HZ,
        "log": "natural",
        "log_floor": LOG_FLOOR,
        "pooling": ["mean", "std_population", "max"],
        "feature_size": FEATURE_SIZE,
    }


def _validate_pcm(value: np.ndarray) -> np.ndarray:
    pcm = np.asarray(value)
    if pcm.ndim != 1:
        raise ValueError("PCM 必须是一维数组")
    if pcm.dtype != np.int16:
        raise ValueError("PCM 必须使用 int16 dtype")
    return pcm


def _extract_batch(windows: np.ndarray) -> np.ndarray:
    floating = windows.astype(np.float64)
    floating -= floating.mean(axis=1, keepdims=True)
    frames = np.lib.stride_tricks.sliding_window_view(
        floating, FRAME_SAMPLES, axis=1
    )[:, ::HOP_SAMPLES, :]
    frames = frames * np.hanning(FRAME_SAMPLES)[None, None, :]
    spectrum = np.fft.rfft(frames, n=FFT_SIZE, axis=2)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    mel_power = power @ _mel_filterbank().T
    return _pool_log_mel(mel_power)


def _pool_log_mel(mel_power: np.ndarray) -> np.ndarray:
    log_mel = np.log(np.maximum(mel_power, LOG_FLOOR))
    return np.concatenate(
        (
            log_mel.mean(axis=1),
            log_mel.std(axis=1),
            log_mel.max(axis=1),
        ),
        axis=1,
    )


@lru_cache(maxsize=1)
def _mel_filterbank() -> np.ndarray:
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE)
    mel_min = _hz_to_mel(MIN_HZ)
    mel_max = _hz_to_mel(MAX_HZ)
    edges = _mel_to_hz(np.linspace(mel_min, mel_max, MEL_BANDS + 2))
    filters = np.zeros((MEL_BANDS, frequencies.size), dtype=np.float64)
    for index in range(MEL_BANDS):
        left, center, right = edges[index : index + 3]
        filters[index] = np.maximum(
            0.0,
            np.minimum(
                (frequencies - left) / (center - left),
                (right - frequencies) / (right - center),
            ),
        )
    return filters


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)
