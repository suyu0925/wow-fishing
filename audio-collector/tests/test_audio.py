import unittest

import numpy as np

from wow_audio_collector.audio import RealtimeAudioTimeline, StreamingLinearResampler


class StreamingLinearResamplerTests(unittest.TestCase):
    def test_resampling_across_blocks_preserves_expected_frame_count(self) -> None:
        source_rate = 48_000
        target_rate = 16_000
        source = np.arange(source_rate, dtype=np.int16)
        resampler = StreamingLinearResampler(source_rate, target_rate)

        outputs = []
        for start in range(0, source.size, 1024):
            outputs.append(resampler.process(source[start : start + 1024]))
        output = np.concatenate(outputs)

        self.assertEqual(target_rate, output.size)
        np.testing.assert_array_equal(source[::3], output)


class RealtimeAudioTimelineTests(unittest.TestCase):
    def test_silence_filler_preserves_elapsed_time_without_callbacks(self) -> None:
        timeline = RealtimeAudioTimeline(sample_rate=16_000)
        timeline.start(0)

        filler_target = timeline.filler_target(1_000_000_000)
        timeline.commit(filler_target)
        stop_target = timeline.pause(1_000_000_000)
        timeline.commit(stop_target - timeline.written_frames)

        self.assertEqual(14_400, filler_target)
        self.assertEqual(16_000, timeline.written_frames)

    def test_packet_replaces_reserved_realtime_gap(self) -> None:
        timeline = RealtimeAudioTimeline(sample_rate=16_000)
        timeline.start(0)
        timeline.commit(timeline.filler_target(1_000_000_000))

        silence_frames, trim_frames = timeline.plan_packet(
            frame_count=1_600, now_ns=1_000_000_000
        )

        self.assertEqual(0, silence_frames)
        self.assertEqual(0, trim_frames)


if __name__ == "__main__":
    unittest.main()
