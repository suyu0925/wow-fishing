from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from .audio import AudioCaptureError, AudioRecorder, LoopbackDevice
from .config import RecorderConfig
from .hotkeys import HotkeyController
from .session import RecordingSession


class Collector:
    def __init__(
        self,
        config: RecorderConfig,
        mode: str,
        device: LoopbackDevice,
        note: str | None = None,
        output: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.mode = mode
        self.device = device
        self.note = note
        self.output = output
        self._stop_event = threading.Event()
        self._callback_error: BaseException | None = None
        self._session: RecordingSession | None = None
        self._recorder: AudioRecorder | None = None
        self._positive_count = 0
        self._negative_count = 0

    def run(self) -> Path:
        audio_metadata = {
            "sample_rate": self.config.sample_rate,
            "channels": 1,
            "sample_width_bytes": 2,
            "chunk_seconds": self.config.chunk_seconds,
            "source_device_index": self.device.index,
            "source_device_name": self.device.name,
            "source_sample_rate": self.device.sample_rate,
            "source_channels": self.device.channels,
        }
        self._session = RecordingSession.create(
            data_dir=self.config.data_dir,
            mode=self.mode,
            audio_metadata=audio_metadata,
            hotkeys=self.config.hotkeys.as_dict(),
            note=self.note,
        )
        self._recorder = AudioRecorder(
            device=self.device,
            output_dir=self._session.audio_directory,
            sample_rate=self.config.sample_rate,
            chunk_seconds=self.config.chunk_seconds,
            queue_seconds=self.config.queue_seconds,
        )
        callbacks = {
            self.config.hotkeys.positive: self._mark_positive,
            self.config.hotkeys.hard_negative: self._mark_hard_negative,
            self.config.hotkeys.undo: self._undo,
            self.config.hotkeys.pause_resume: self._toggle_pause,
            self.config.hotkeys.quit: self._request_stop,
        }
        hotkeys = HotkeyController(callbacks)
        error: BaseException | None = None
        no_source_warning_printed = False

        try:
            self._recorder.start()
            self._session.control("start", 0)
            hotkeys.start()
            self._print_started()
            recording_started_at = time.monotonic()
            while not self._stop_event.wait(0.2):
                if self._callback_error is not None:
                    raise self._callback_error
                if self._recorder.failure is not None:
                    raise AudioCaptureError(str(self._recorder.failure))
                if (
                    not no_source_warning_printed
                    and time.monotonic() - recording_started_at >= 5
                    and self._recorder.stats()["peak_amplitude"] == 0
                ):
                    self.output(
                        "提示：尚未从所选设备检测到非静音音频；程序正在写入静音。"
                        "请播放一个系统声音，或检查游戏是否输出到该设备。"
                    )
                    no_source_warning_printed = True
        except KeyboardInterrupt:
            self.output("\n收到 Ctrl+C，正在保存会话……")
        except BaseException as exc:
            error = exc
        finally:
            hotkeys.stop()
            if self._recorder is not None:
                current_sample = self._recorder.current_sample
                try:
                    self._session.control("stop", current_sample)
                except OSError as exc:
                    if error is None:
                        error = exc
                self._recorder.stop()
                if self._recorder.failure is not None and error is None:
                    error = self._recorder.failure
                stats = self._recorder.stats()
                if stats.get("peak_amplitude", 0) == 0:
                    self.output(
                        "警告：本次会话没有捕获到任何非静音声音，"
                        "生成的 WAV 仅包含静音。"
                    )
            else:
                stats = {}

            status = "error" if error else "completed"
            try:
                self._session.finalize(
                    status=status,
                    audio_stats=stats,
                    error=str(error) if error else None,
                )
            finally:
                self._session.close()

        if error is not None:
            raise error
        self.output(f"会话已保存: {self._session.directory}")
        return self._session.directory

    def _mark_positive(self) -> None:
        self._run_callback(self._record_label, "positive")

    def _mark_hard_negative(self) -> None:
        self._run_callback(self._record_label, "hard_negative")

    def _record_label(self, label: str) -> None:
        assert self._recorder is not None and self._session is not None
        if not self._recorder.is_recording:
            self.output("录音已暂停，忽略本次标注")
            return
        sample = self._recorder.current_sample
        event = self._session.label(label, sample)
        if label == "positive":
            self._positive_count += 1
            name = "正样本"
        else:
            self._negative_count += 1
            name = "困难负样本"
        self.output(
            f"已标记{name} #{self._positive_count if label == 'positive' else self._negative_count} "
            f"@ {event['audio_time_s']:.3f}s"
        )

    def _undo(self) -> None:
        self._run_callback(self._undo_impl)

    def _undo_impl(self) -> None:
        assert self._recorder is not None and self._session is not None
        target = self._session.undo(self._recorder.current_sample)
        if target is None:
            self.output("没有可撤销的标注")
        else:
            self.output(f"已撤销最近标注: {target[:8]}")

    def _toggle_pause(self) -> None:
        self._run_callback(self._toggle_pause_impl)

    def _toggle_pause_impl(self) -> None:
        assert self._recorder is not None and self._session is not None
        if self._recorder.is_recording:
            self._recorder.pause()
            self._session.control("pause", self._recorder.current_sample)
            self.output("录音已暂停")
        else:
            if self._recorder.failure is not None:
                raise AudioCaptureError(str(self._recorder.failure))
            self._recorder.resume()
            self._session.control("resume", self._recorder.current_sample)
            self.output("录音已恢复")

    def _request_stop(self) -> None:
        self._stop_event.set()

    def _run_callback(self, callback: Callable[..., None], *args: object) -> None:
        try:
            callback(*args)
        except BaseException as exc:
            self._callback_error = exc
            self._stop_event.set()

    def _print_started(self) -> None:
        assert self._session is not None
        self.output(f"录音已开始，模式: {self.mode}")
        self.output(f"会话目录: {self._session.directory}")
        self.output(f"正样本: {self.config.hotkeys.positive}")
        self.output(f"困难负样本: {self.config.hotkeys.hard_negative}")
        self.output(f"撤销: {self.config.hotkeys.undo}")
        self.output(f"暂停/恢复: {self.config.hotkeys.pause_resume}")
        self.output(f"结束并保存: {self.config.hotkeys.quit}")
        self.output("采集器不会播放提示音，避免污染录音。")
