from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .vision import Candidate

if TYPE_CHECKING:
    from .windows import GameWindow, WindowsCapture
    from .windows_pickup import WindowsPickup


PICKUP_WAIT_SECONDS = 0.5


@dataclass
class FishingRound:
    id: str
    window: GameWindow
    landed_sample: int
    deadline_ns: int
    armed_sample: int | None = None
    point: tuple[int, int] | None = None
    manual_sample: int | None = None
    pickup_sample: int | None = None
    peak_score: float | None = None
    review_started_sample: int | None = None
    review_bite_sample: int | None = None


class PickupTiming:
    def __init__(
        self, desktop: WindowsCapture, model_dir: Path, device_index: int | None,
        timeout: float, log_path: Path, *, pickup: WindowsPickup | None = None,
        cast_binding: str | None = None,
    ) -> None:
        try:
            from wow_audio_collector.audio import AudioRecorder, choose_loopback_device, discover_loopback_devices
            from wow_audio_collector.feedback import ScreenOverlay
            from wow_audio_training.features import SAMPLE_RATE, WINDOW_SAMPLES
            from wow_audio_training.listening import StreamingScorer
            from wow_audio_training.model import NumpyBiteModel
        except ModuleNotFoundError as exc:
            raise ValueError("拾取模拟需要在当前虚拟环境安装 audio-collector 和 audio-training") from exc

        self.desktop = desktop
        self.pickup = pickup
        self.cast_binding = cast_binding
        self.completed = False
        self.last_finish_reason: str | None = None
        self.model = NumpyBiteModel.load(model_dir)
        self.device = choose_loopback_device(discover_loopback_devices(), device_index)
        self.sample_rate = SAMPLE_RATE
        self.window_samples = WINDOW_SAMPLES
        self.timeout_ns = round(timeout * 1_000_000_000)
        self.log_path = log_path
        self.round: FishingRound | None = None
        self.scores: deque[tuple[int, float, bool]] = deque(maxlen=128)
        self.overlay = ScreenOverlay()
        self.started_ns = 0
        self.warned_silent = False
        scorer = StreamingScorer(self.model)
        above = False

        def on_pcm(data: bytes) -> None:
            nonlocal above
            for sample, score in scorer.feed(data):
                hit = score >= self.model.threshold
                self.scores.append((sample, score, hit and not above))
                above = hit

        self.recorder = AudioRecorder(
            self.device, None, SAMPLE_RATE, chunk_seconds=60, queue_seconds=2, on_pcm=on_pcm,
        )

    def __enter__(self) -> PickupTiming:
        try:
            self.overlay.start()
            self.recorder.start()
            self.started_ns = time.monotonic_ns()
            self._write("run_started", device_index=self.device.index, device_name=self.device.name,
                        threshold=self.model.threshold, timeout_seconds=self.timeout_ns / 1e9,
                        mode=("cast" if self.cast_binding is not None
                              else "pickup" if self.pickup is not None else "dry-run"),
                        cast_key=self.cast_binding)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        print(f"运行日志 {self.log_path.resolve()}")
        print(f"监听 [{self.device.index}] {self.device.name}，阈值 {self.model.threshold:.6f}", flush=True)
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            self.finish("stopped" if exc is None or isinstance(exc, KeyboardInterrupt) else "error")
        finally:
            try:
                self.recorder.stop()
            finally:
                self.overlay.stop()

    @property
    def sample(self) -> int:
        return self.recorder.current_sample

    def begin(
        self, round_id: str, window: GameWindow, landed_sample: int, landed_ns: int,
        analysis_dir: Path,
    ) -> None:
        self.completed = False
        self.last_finish_reason = None
        self.round = FishingRound(round_id, window, landed_sample, landed_ns + self.timeout_ns)
        self._write("round_started", analysis_dir=str(analysis_dir.resolve()),
                    landed_sample=landed_sample, client_screen_bounds=window.bounds)

    def cast(self, round_id: str, window: GameWindow, key: int) -> bool:
        from .windows_pickup import PickupBlocked

        assert self.pickup is not None
        self.completed = False
        self.last_finish_reason = None
        self.scores.clear()
        self.round = FishingRound(round_id, window, self.sample, time.monotonic_ns() + 8_000_000_000)
        self._write("cast_requested", key=self.cast_binding, client_screen_bounds=window.bounds)
        try:
            self.pickup.cast(window, key)
        except PickupBlocked as exc:
            self._write("cast_blocked", reason=str(exc))
            self.finish("cast_blocked")
            print(f"已取消抛竿，{exc}", flush=True)
            return False
        except (OSError, RuntimeError) as exc:
            self._write("cast_failed", reason=str(exc))
            self.finish("cast_failed")
            raise
        self._write("cast_sent")
        print("Windows 已接收抛竿输入。", flush=True)
        return True

    def start_review(self) -> None:
        assert self.round is not None
        self.round.review_started_sample = self.sample

    def review(self, record: dict | None, *, timed_out: bool = False) -> None:
        current = self.round
        if current is None:
            return
        if self.desktop.foreground_window() != current.window:
            self.finish("window_changed")
            return
        if current.review_started_sample is not None:
            if self.update():
                return
            if current.review_bite_sample is not None:
                self.finish("bite_during_review")
                return
            current.review_started_sample = None
        if time.monotonic_ns() >= current.deadline_ns:
            self.finish("timeout")
            return
        if record is None:
            self.finish("review_timeout" if timed_out else "review_skipped")
            return
        if record["actual_point"] is None:
            self.finish("no_bobber")
            return
        self.arm(tuple(record["actual_point"]), review_id=record["review_id"])

    def arm(
        self, point: tuple[int, int], *, review_id: str | None = None,
        score: float | None = None,
    ) -> None:
        current = self.round
        if current is None:
            return
        if self.desktop.foreground_window() != current.window:
            self.finish("window_changed")
            return
        if time.monotonic_ns() >= current.deadline_ns:
            self.finish("timeout")
            return
        current.point = point
        current.armed_sample = self.sample
        self._write(
            "armed", point=current.point, armed_sample=current.armed_sample, review_id=review_id,
            position_source="review" if review_id is not None else "automatic", vision_score=score,
        )
        if review_id is not None:
            self.overlay.show("已确认浮标，等待上钩", "info")
        else:
            print(f"已自动定位浮标 {point}，等待上钩。", flush=True)

    def locating_finished(self, reason: str) -> None:
        self._write("landing_search_finished", reason=reason)

    def mark_bite(self) -> None:
        current = self.round
        if current is None or current.manual_sample is not None:
            return
        if self.desktop.foreground_window() != current.window:
            return
        current.manual_sample = self.sample
        self._write("manual_bite", audio_sample=current.manual_sample)
        print("已记录人工上钩时间", flush=True)

    def update(self) -> str | None:
        now = time.monotonic_ns()
        if self.recorder.failure is not None:
            raise RuntimeError(f"音频监听失败：{self.recorder.failure}")
        if not self.recorder.stream_active:
            raise RuntimeError("WASAPI 回环音频流已停止")
        if not self.warned_silent and now - self.started_ns >= 5_000_000_000:
            if self.recorder.stats()["peak_amplitude"] == 0:
                print("当前设备尚未采集到非静音音频，请检查游戏的输出设备。", flush=True)
            self.warned_silent = True

        current = self.round
        reason = None
        if current is not None:
            if self.desktop.foreground_window() != current.window:
                reason = "window_changed"
            elif now >= current.deadline_ns and current.review_bite_sample is None:
                reason = "timeout"
        if reason:
            self.finish(reason)
            current = None
        while self.scores:
            sample, score, rising = self.scores.popleft()
            if current is not None:
                self._score(current, sample, score, rising)
                if self.round is None:
                    break
        return reason

    def _score(self, current: FishingRound, sample: int, score: float, rising: bool) -> None:
        if current.review_started_sample is not None:
            if (
                current.review_bite_sample is None
                and rising
                and sample > current.review_started_sample
                and self.sample - sample <= self.sample_rate // 2
                and time.monotonic_ns() < current.deadline_ns
            ):
                current.review_bite_sample = sample
                self._write("bite_during_review", audio_sample=sample, score=score)
                print("复核期间检测到上钩，本轮将在复核结束后收尾。", flush=True)
            return
        if (
            current.armed_sample is None
            or current.pickup_sample is not None
            or sample <= current.armed_sample
            or sample < current.landed_sample + self.window_samples
        ):
            return
        current.peak_score = max(current.peak_score or 0.0, score)
        audio_age = self.sample - sample
        if not rising or audio_age > self.sample_rate // 2:
            return
        if self.desktop.foreground_window() != current.window or time.monotonic_ns() >= current.deadline_ns:
            return
        assert current.point is not None
        current.pickup_sample = sample
        self._write("pickup_requested" if self.pickup is not None else "simulated_pickup",
                    audio_sample=sample, score=score, point=current.point,
                    audio_age_ms=round(1000 * audio_age / self.sample_rate, 1))
        if self.pickup is not None:
            self._execute_pickup(current, sample)
            return
        x, y = current.point
        if self.desktop.show_marker(
            current.window, Candidate("dry_run", (x, y, x + 1, y + 1), current.point, score),
            seconds=2,
        ):
            self.overlay.show(f"模拟拾取  {score:.3f}", "positive")
        print(f"模拟拾取 {current.point}，上钩分数 {score:.4f}", flush=True)

    def _execute_pickup(self, current: FishingRound, sample: int) -> None:
        from .windows_pickup import PickupBlocked

        assert self.pickup is not None and current.point is not None
        remaining_samples = max(0, self.sample_rate // 2 - (self.sample - sample))
        fresh_until_ns = time.monotonic_ns() + remaining_samples * 1_000_000_000 // self.sample_rate
        deadline = min(current.deadline_ns, fresh_until_ns)
        try:
            screen_point = self.pickup.click(current.window, current.point, deadline)
        except PickupBlocked as exc:
            self._write("pickup_blocked", reason=str(exc))
            self.finish("pickup_blocked")
            print(f"已取消拾取：{exc}", flush=True)
        except (OSError, RuntimeError) as exc:
            self._write("pickup_failed", reason=str(exc))
            self.finish("pickup_failed")
            raise
        else:
            self._write("pickup_sent", point=current.point, screen_point=screen_point)
            print(f"已发送拾取右键，等待 {PICKUP_WAIT_SECONDS:g} 秒后将鼠标移到右下角。", flush=True)
            if self.pickup.stopped.wait(PICKUP_WAIT_SECONDS):
                self.finish("emergency_stop")
                return
            try:
                parked_point = self.pickup.park_cursor(current.window)
            except (PickupBlocked, OSError) as exc:
                self._write("cursor_park_blocked", reason=str(exc))
                self.finish("cursor_park_blocked")
                print(f"未能将鼠标移到右下角，{exc}", flush=True)
                return
            self._write("cursor_parked", screen_point=parked_point)
            self.finish("pickup_sent")

    def finish(self, reason: str) -> None:
        current = self.round
        if current is None:
            return
        offset = None
        if current.pickup_sample is not None and current.manual_sample is not None:
            offset = round(1000 * (current.pickup_sample - current.manual_sample) / self.sample_rate, 1)
        self._write("round_finished", reason=reason, armed=current.armed_sample is not None,
                    peak_score=current.peak_score,
                    simulated=self.pickup is None and current.pickup_sample is not None,
                    manual_marked=current.manual_sample is not None, relative_to_manual_ms=offset)
        self.round = None
        self.completed = True
        self.last_finish_reason = reason
        self.desktop.hide_marker()

    def loop_stopped(self, reason: str, **details: object) -> None:
        self._write("loop_stopped", reason=reason, **details)

    def loop_started(self, round_number: int) -> None:
        self._write("loop_round_started", round_number=round_number)

    def loop_recovering(self, reason: str, round_number: int) -> None:
        self._write("loop_recovering", reason=reason, round_number=round_number)

    def _write(self, kind: str, **details: object) -> None:
        entry = {
            "schema_version": 1,
            "event_id": uuid4().hex,
            "kind": kind,
            "monotonic_ns": time.monotonic_ns(),
            "model_id": self.model.metadata["model_id"],
            "round_id": self.round.id if self.round is not None else None,
            **details,
        }
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
