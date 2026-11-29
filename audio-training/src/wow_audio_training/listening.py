from __future__ import annotations

import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .features import SAMPLE_RATE, SLIDING_HOP_SAMPLES, WINDOW_SAMPLES
from .model import NumpyBiteModel


class StreamingScorer:
    def __init__(self, model: NumpyBiteModel) -> None:
        self.model = model
        self._buffer = b""
        self._start_sample = 0

    def feed(self, pcm: bytes) -> Iterator[tuple[int, float]]:
        self._buffer += pcm
        window_bytes = 2 * WINDOW_SAMPLES
        hop_bytes = 2 * SLIDING_HOP_SAMPLES
        while len(self._buffer) >= window_bytes:
            window = np.frombuffer(self._buffer, dtype="<i2", count=WINDOW_SAMPLES)
            end_sample = self._start_sample + WINDOW_SAMPLES
            self._buffer = self._buffer[hop_bytes:]
            self._start_sample += SLIDING_HOP_SAMPLES
            yield end_sample, self.model.score_window(window)


def listen(
    model_dir: Path, device_index: int | None, show_overlay: bool, seconds: float | None
) -> None:
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("--seconds 必须是有限的正数")
    model = NumpyBiteModel.load(model_dir)
    try:
        from wow_audio_collector.audio import (
            AudioCaptureError,
            AudioDependencyError,
            AudioRecorder,
            choose_loopback_device,
            discover_loopback_devices,
        )
        from wow_audio_collector.feedback import OverlayError, ScreenOverlay
    except ModuleNotFoundError as exc:
        raise ValueError(
            "实时监听需要在当前 Python 环境安装 audio-collector，请参考安装说明"
        ) from exc

    try:
        device = choose_loopback_device(discover_loopback_devices(), device_index)
        scorer = StreamingScorer(model)
        overlay = ScreenOverlay() if show_overlay else None
        above_threshold = False
        window_count = 0
        candidate_count = 0
        peak_score = 0.0

        def on_pcm(pcm: bytes) -> None:
            nonlocal above_threshold, window_count, candidate_count, peak_score
            for end_sample, probability in scorer.feed(pcm):
                window_count += 1
                peak_score = max(peak_score, probability)
                hit = probability >= model.threshold
                if hit and not above_threshold:
                    candidate_count += 1
                    print(
                        f"{end_sample / SAMPLE_RATE:8.2f}s  上钩候选 "
                        f"#{candidate_count}  分数 {probability:.4f}",
                        flush=True,
                    )
                    if overlay is not None:
                        overlay.show(f"上钩候选  {probability:.4f}", "positive")
                above_threshold = hit

        recorder = AudioRecorder(
            device=device,
            output_dir=None,
            sample_rate=SAMPLE_RATE,
            chunk_seconds=60,
            queue_seconds=2,
            on_pcm=on_pcm,
        )
        print(f"模型 {model.metadata['model_id']}，阈值 {model.threshold:.6f}", flush=True)
        print(f"回环设备 [{device.index}] {device.name}", flush=True)
        try:
            if overlay is not None:
                overlay.start()
            recorder.start()
            print("已开始监听，返回游戏手动钓鱼，按 Ctrl+C 停止", flush=True)
            started = time.monotonic()
            warned_silent = False
            while seconds is None or time.monotonic() - started < seconds:
                if recorder.failure is not None:
                    raise AudioCaptureError(str(recorder.failure)) from recorder.failure
                if not recorder.stream_active:
                    raise AudioCaptureError("WASAPI 回环音频流已停止")
                if (
                    not warned_silent
                    and time.monotonic() - started >= 5
                    and recorder.stats()["peak_amplitude"] == 0
                ):
                    message = "尚未收到非静音音频，请检查游戏的输出设备"
                    print(message, flush=True)
                    if overlay is not None:
                        overlay.show(message, "warning")
                    warned_silent = True
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                recorder.stop()
            finally:
                if overlay is not None:
                    overlay.stop()
        if recorder.failure is not None:
            raise AudioCaptureError(str(recorder.failure)) from recorder.failure
        stats = recorder.stats()
        print(
            f"监听结束，已评分 {window_count} 个窗口，"
            f"{candidate_count} 次上钩候选，最高分 {peak_score:.4f}，"
            f"音量峰值 {stats['peak_amplitude']}",
            flush=True,
        )
    except (AudioCaptureError, AudioDependencyError, OverlayError) as exc:
        raise ValueError(str(exc)) from exc
