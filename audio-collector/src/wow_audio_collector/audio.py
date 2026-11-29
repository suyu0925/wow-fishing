from __future__ import annotations

import math
import queue
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


class AudioDependencyError(RuntimeError):
    pass


class AudioCaptureError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoopbackDevice:
    index: int
    name: str
    sample_rate: int
    channels: int
    is_default: bool


def discover_loopback_devices() -> list[LoopbackDevice]:
    pyaudio = _load_pyaudio()
    audio = pyaudio.PyAudio()
    try:
        default_output_name = ""
        try:
            host_info = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_output = audio.get_device_info_by_index(host_info["defaultOutputDevice"])
            default_output_name = str(default_output.get("name", ""))
        except (KeyError, OSError):
            pass

        devices: list[LoopbackDevice] = []
        for raw in audio.get_loopback_device_info_generator():
            channels = int(raw.get("maxInputChannels", 0))
            if channels <= 0:
                continue
            name = str(raw.get("name", f"device-{raw['index']}"))
            devices.append(
                LoopbackDevice(
                    index=int(raw["index"]),
                    name=name,
                    sample_rate=int(round(float(raw["defaultSampleRate"]))),
                    channels=channels,
                    is_default=_device_names_match(default_output_name, name),
                )
            )
        return devices
    finally:
        audio.terminate()


def choose_loopback_device(
    devices: list[LoopbackDevice], requested_index: int | None
) -> LoopbackDevice:
    if not devices:
        raise AudioCaptureError("没有发现可用的 WASAPI Loopback 设备")
    if requested_index is not None:
        for device in devices:
            if device.index == requested_index:
                return device
        available = ", ".join(str(device.index) for device in devices)
        raise AudioCaptureError(
            f"找不到音频设备索引 {requested_index}，可用索引: {available}"
        )
    return next((device for device in devices if device.is_default), devices[0])


class StreamingLinearResampler:
    def __init__(self, source_rate: int, target_rate: int) -> None:
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("采样率必须大于零")
        self.source_rate = source_rate
        self.target_rate = target_rate
        self._source_step = source_rate / target_rate
        self._total_input = 0
        self._next_source_position = 0.0
        self._previous_sample: float | None = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        source = np.asarray(samples, dtype=np.float64).reshape(-1)
        if source.size == 0:
            return np.empty(0, dtype=np.int16)

        block_start = self._total_input
        block_end = block_start + source.size - 1
        if self._previous_sample is None:
            available = source
            available_start = block_start
        else:
            available = np.concatenate(([self._previous_sample], source))
            available_start = block_start - 1

        if self._next_source_position > block_end + 1e-9:
            output = np.empty(0, dtype=np.int16)
        else:
            count = int(
                math.floor(
                    (block_end - self._next_source_position) / self._source_step
                    + 1e-12
                )
            ) + 1
            positions = self._next_source_position + self._source_step * np.arange(count)
            positions = positions[positions <= block_end + 1e-9]
            coordinates = available_start + np.arange(available.size)
            interpolated = np.interp(positions, coordinates, available)
            output = np.rint(np.clip(interpolated, -32768, 32767)).astype("<i2")
            self._next_source_position += self._source_step * positions.size

        self._previous_sample = float(source[-1])
        self._total_input += source.size
        return output


class RealtimeAudioTimeline:
    def __init__(
        self,
        sample_rate: int,
        filler_latency_seconds: float = 0.1,
        alignment_tolerance_seconds: float = 0.01,
    ) -> None:
        self.sample_rate = sample_rate
        self.filler_latency_frames = round(filler_latency_seconds * sample_rate)
        self.alignment_tolerance_frames = round(
            alignment_tolerance_seconds * sample_rate
        )
        self.written_frames = 0
        self._segment_start_frame = 0
        self._segment_start_ns: int | None = None
        self._paused_frame = 0

    @property
    def is_active(self) -> bool:
        return self._segment_start_ns is not None

    def start(self, now_ns: int) -> None:
        self._segment_start_frame = self.written_frames
        self._segment_start_ns = now_ns
        self._paused_frame = self.written_frames

    def pause(self, now_ns: int) -> int:
        target = self.current_sample(now_ns)
        self._paused_frame = target
        self._segment_start_ns = None
        return target

    def resume(self, now_ns: int) -> None:
        self._segment_start_frame = max(self._paused_frame, self.written_frames)
        self._segment_start_ns = now_ns

    def current_sample(self, now_ns: int) -> int:
        if self._segment_start_ns is None:
            return max(self._paused_frame, self.written_frames)
        return max(self._expected_sample(now_ns), self.written_frames)

    def filler_target(self, now_ns: int) -> int:
        if self._segment_start_ns is None:
            return self.written_frames
        return max(
            self._segment_start_frame,
            self._expected_sample(now_ns) - self.filler_latency_frames,
        )

    def plan_packet(self, frame_count: int, now_ns: int) -> tuple[int, int]:
        if self._segment_start_ns is None:
            return 0, frame_count
        packet_start = max(
            self._segment_start_frame,
            self._expected_sample(now_ns) - frame_count,
        )
        delta = packet_start - self.written_frames
        if delta > self.alignment_tolerance_frames:
            return delta, 0
        if delta < -self.alignment_tolerance_frames:
            return 0, min(-delta, frame_count)
        return 0, 0

    def commit(self, frame_count: int) -> None:
        self.written_frames += frame_count

    def _expected_sample(self, now_ns: int) -> int:
        assert self._segment_start_ns is not None
        elapsed_ns = max(0, now_ns - self._segment_start_ns)
        elapsed_frames = round(elapsed_ns * self.sample_rate / 1_000_000_000)
        return self._segment_start_frame + elapsed_frames


class ChunkedWaveWriter:
    def __init__(self, output_dir: Path, sample_rate: int, chunk_seconds: int) -> None:
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.max_chunk_frames = sample_rate * chunk_seconds
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._wave: wave.Wave_write | None = None
        self._chunk_path: Path | None = None
        self._chunk_index = 0
        self._chunk_frames = 0
        self._total_frames = 0
        self.chunks: list[dict[str, Any]] = []

    def write(self, data: bytes) -> None:
        if len(data) % 2:
            raise AudioCaptureError("写入的 PCM 数据长度不是 16-bit 对齐")

        remaining_frames = len(data) // 2
        offset_frames = 0
        while remaining_frames:
            if self._wave is None:
                self._open_chunk()
            writable_frames = min(
                remaining_frames, self.max_chunk_frames - self._chunk_frames
            )
            byte_start = offset_frames * 2
            byte_end = byte_start + writable_frames * 2
            self._wave.writeframesraw(data[byte_start:byte_end])
            self._chunk_frames += writable_frames
            self._total_frames += writable_frames
            remaining_frames -= writable_frames
            offset_frames += writable_frames
            if self._chunk_frames == self.max_chunk_frames:
                self._close_chunk()

    def close(self) -> None:
        self._close_chunk()

    def _open_chunk(self) -> None:
        self._chunk_index += 1
        self._chunk_path = self.output_dir / f"audio_{self._chunk_index:04d}.wav"
        self._wave = wave.open(str(self._chunk_path), "wb")
        self._wave.setnchannels(1)
        self._wave.setsampwidth(2)
        self._wave.setframerate(self.sample_rate)
        self._chunk_frames = 0

    def _close_chunk(self) -> None:
        if self._wave is None or self._chunk_path is None:
            return
        self._wave.close()
        self.chunks.append(
            {
                "file": self._chunk_path.name,
                "start_sample": self._total_frames - self._chunk_frames,
                "frames": self._chunk_frames,
            }
        )
        self._wave = None
        self._chunk_path = None
        self._chunk_frames = 0


class AudioRecorder:
    def __init__(
        self,
        device: LoopbackDevice,
        output_dir: Path | None,
        sample_rate: int,
        chunk_seconds: int,
        queue_seconds: int,
        frames_per_buffer: int = 1024,
        *,
        on_pcm: Callable[[bytes], None] | None = None,
    ) -> None:
        if (output_dir is None) == (on_pcm is None):
            raise ValueError("请指定 WAV 输出目录或 PCM 消费函数")
        self.device = device
        self.output_dir = output_dir
        self._on_pcm = on_pcm
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.queue_seconds = queue_seconds
        self.frames_per_buffer = frames_per_buffer
        queue_blocks = max(
            8,
            math.ceil(queue_seconds * device.sample_rate / frames_per_buffer),
        )
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=queue_blocks)
        self._resampler = StreamingLinearResampler(device.sample_rate, sample_rate)
        self._lock = threading.RLock()
        self._writer_thread: threading.Thread | None = None
        self._timeline_thread: threading.Thread | None = None
        self._timeline_stop = threading.Event()
        self._writer: ChunkedWaveWriter | None = None
        self._audio: Any = None
        self._stream: Any = None
        self._pyaudio: ModuleType | None = None
        self._started = False
        self._paused = False
        self._failure: BaseException | None = None
        self._timeline = RealtimeAudioTimeline(sample_rate)
        self._dropped_frames = 0
        self._overflow_blocks = 0
        self._status_flags: dict[str, int] = {}
        self._source_packets = 0
        self._source_output_frames = 0
        self._peak_amplitude = 0

    @property
    def current_sample(self) -> int:
        with self._lock:
            return self._timeline.current_sample(time.monotonic_ns())

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._started and not self._paused and self._failure is None

    @property
    def failure(self) -> BaseException | None:
        return self._failure

    @property
    def stream_active(self) -> bool:
        return self._stream is not None and self._stream.is_active()

    def start(self) -> None:
        if self._started:
            raise AudioCaptureError("录音器已经启动")

        self._pyaudio = _load_pyaudio()
        self._audio = self._pyaudio.PyAudio()
        if self.output_dir is not None:
            self._writer = ChunkedWaveWriter(
                self.output_dir, self.sample_rate, self.chunk_seconds
            )
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="audio-writer",
            daemon=True,
        )
        self._writer_thread.start()

        try:
            self._stream = self._audio.open(
                format=self._pyaudio.paInt16,
                channels=self.device.channels,
                rate=self.device.sample_rate,
                input=True,
                input_device_index=self.device.index,
                frames_per_buffer=self.frames_per_buffer,
                stream_callback=self._audio_callback,
                start=False,
            )
            with self._lock:
                self._timeline.start(time.monotonic_ns())
                self._started = True
                self._paused = False
            self._timeline_thread = threading.Thread(
                target=self._timeline_loop,
                name="audio-timeline",
                daemon=True,
            )
            self._timeline_thread.start()
            self._stream.start_stream()
        except BaseException:
            self.stop()
            raise

    def pause(self) -> None:
        with self._lock:
            if not self._started or self._paused:
                return
            target_sample = self._timeline.pause(time.monotonic_ns())
            self._paused = True
        self._stream.stop_stream()
        with self._lock:
            self._enqueue_silence_to_locked(target_sample)

    def resume(self) -> None:
        with self._lock:
            if not self._started or not self._paused:
                return
            self._timeline.resume(time.monotonic_ns())
            self._paused = False
        try:
            self._stream.start_stream()
        except BaseException:
            with self._lock:
                self._timeline.pause(time.monotonic_ns())
                self._paused = True
            raise

    def stop(self) -> None:
        target_sample: int | None = None
        with self._lock:
            if self._started:
                target_sample = self._timeline.pause(time.monotonic_ns())
                self._paused = True

        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
            except OSError:
                pass
            try:
                self._stream.close()
            except OSError:
                pass
            self._stream = None

        self._timeline_stop.set()
        if self._timeline_thread is not None:
            self._timeline_thread.join(timeout=2)
            self._timeline_thread = None

        if target_sample is not None and self._failure is None:
            try:
                with self._lock:
                    self._enqueue_silence_to_locked(target_sample)
            except BaseException as exc:
                self._set_failure(exc)

        if self._writer_thread is not None and self._writer_thread.is_alive():
            while self._writer_thread.is_alive():
                try:
                    self._queue.put(None, timeout=0.2)
                    break
                except queue.Full:
                    continue
            self._writer_thread.join(timeout=10)
            if self._writer_thread.is_alive() and self._failure is None:
                self._failure = AudioCaptureError("音频写入线程未能正常结束")

        if self._audio is not None:
            self._audio.terminate()
            self._audio = None
        self._started = False
        self._paused = False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            stats: dict[str, Any] = {
                "sample_rate": self.sample_rate,
                "frames": self._timeline.written_frames,
                "duration_s": round(
                    self._timeline.written_frames / self.sample_rate, 3
                ),
                "dropped_frames": self._dropped_frames,
                "overflow_blocks": self._overflow_blocks,
                "status_flags": dict(self._status_flags),
                "source_packets": self._source_packets,
                "source_output_frames": self._source_output_frames,
                "peak_amplitude": self._peak_amplitude,
            }
        stats["chunks"] = list(self._writer.chunks) if self._writer else []
        return stats

    def _audio_callback(
        self,
        input_data: bytes,
        frame_count: int,
        time_info: dict[str, float],
        status_flags: int,
    ) -> tuple[None, int]:
        del frame_count, time_info
        assert self._pyaudio is not None
        if status_flags:
            with self._lock:
                key = str(status_flags)
                self._status_flags[key] = self._status_flags.get(key, 0) + 1

        try:
            samples = np.frombuffer(input_data, dtype="<i2")
            if samples.size % self.device.channels:
                raise AudioCaptureError("音频回调数据无法按声道数对齐")
            frames = samples.reshape(-1, self.device.channels)
            mono = frames.astype(np.float64).mean(axis=1)
            output = self._resampler.process(mono)
            if output.size:
                with self._lock:
                    if not self._started or self._paused:
                        return None, self._pyaudio.paContinue
                    self._source_packets += 1
                    self._source_output_frames += int(output.size)
                    peak = int(np.max(np.abs(output.astype(np.int32))))
                    self._peak_amplitude = max(self._peak_amplitude, peak)
                    silence_frames, trim_frames = self._timeline.plan_packet(
                        int(output.size), time.monotonic_ns()
                    )
                    if silence_frames:
                        self._enqueue_silence_to_locked(
                            self._timeline.written_frames + silence_frames
                        )
                    remaining = output[trim_frames:]
                    if remaining.size:
                        self._enqueue_pcm_locked(
                            remaining.tobytes(), int(remaining.size)
                        )
        except BaseException as exc:
            self._set_failure(exc)
            return None, self._pyaudio.paAbort
        return None, self._pyaudio.paContinue

    def _writer_loop(self) -> None:
        writer = self._writer
        consume = writer.write if writer is not None else self._on_pcm
        assert consume is not None
        try:
            while True:
                data = self._queue.get()
                if data is None:
                    break
                consume(data)
        except BaseException as exc:
            self._set_failure(exc)
        finally:
            if writer is not None:
                try:
                    writer.close()
                except BaseException as exc:
                    self._set_failure(exc)

    def _timeline_loop(self) -> None:
        while not self._timeline_stop.wait(0.02):
            try:
                with self._lock:
                    if not self._started or self._paused or self._failure is not None:
                        continue
                    target_sample = self._timeline.filler_target(time.monotonic_ns())
                    self._enqueue_silence_to_locked(target_sample)
            except BaseException as exc:
                self._set_failure(exc)
                return

    def _enqueue_silence_to_locked(self, target_sample: int) -> None:
        max_block_frames = max(1, self.sample_rate // 10)
        while self._timeline.written_frames < target_sample:
            frame_count = min(
                max_block_frames, target_sample - self._timeline.written_frames
            )
            self._enqueue_pcm_locked(b"\x00\x00" * frame_count, frame_count)

    def _enqueue_pcm_locked(self, payload: bytes, frame_count: int) -> None:
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            self._dropped_frames += frame_count
            self._overflow_blocks += 1
            raise AudioCaptureError("录音队列溢出，已停止以避免生成错误标注")
        self._timeline.commit(frame_count)

    def _set_failure(self, exc: BaseException) -> None:
        if self._failure is None:
            self._failure = exc


def _load_pyaudio() -> ModuleType:
    try:
        import pyaudiowpatch as pyaudio
    except ImportError as exc:
        raise AudioDependencyError(
            "缺少 PyAudioWPatch，请先执行: python -m pip install -e ."
        ) from exc
    return pyaudio


def _device_names_match(default_name: str, loopback_name: str) -> bool:
    if not default_name:
        return False
    normalized_default = default_name.casefold().replace(" [loopback]", "").strip()
    normalized_loopback = loopback_name.casefold().replace(" [loopback]", "").strip()
    return (
        normalized_default in normalized_loopback
        or normalized_loopback in normalized_default
    )
