import ctypes
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call


@unittest.skipUnless(sys.platform == "win32", "Win32 pickup")
class PickupTests(unittest.TestCase):
    def setUp(self) -> None:
        from wow_bobber_vision.windows import GameWindow
        from wow_bobber_vision.windows_pickup import WindowsPickup

        self.window = GameWindow(10, "Fixture", (-1000, 50, 0, 600), 144)
        self.desktop = Mock()
        self.desktop.foreground_window.return_value = self.window
        self.api = self.desktop.api
        self.api.GetAsyncKeyState.return_value = 0
        self.api.WindowFromPoint.return_value = 11
        self.api.GetAncestor.return_value = 10
        self.api.SetCursorPos.return_value = 1
        self.api.SendInput.return_value = 2
        self.api.MapVirtualKeyW.return_value = 0x42
        self.api.GetCursorPos.side_effect = self._read_cursor
        self.pickup = WindowsPickup(self.desktop)
        self.deadline = time.monotonic_ns() + 1_000_000_000

    def _read_cursor(self, point) -> int:
        point._obj.x, point._obj.y = self.api.SetCursorPos.call_args.args
        return 1

    def _cursor_at(self, x: int, y: int) -> None:
        def read_cursor(point) -> int:
            point._obj.x, point._obj.y = x, y
            return 1

        self.api.GetCursorPos.side_effect = read_cursor

    def test_click_uses_physical_screen_point_and_one_right_button_pair(self) -> None:
        self.assertEqual((-800, 140), self.pickup.click(self.window, (200, 90), self.deadline))
        count, events, size = self.api.SendInput.call_args.args
        self.assertEqual(2, count)
        self.assertEqual([0x0008, 0x0010], [entry.mouse.flags for entry in events])
        self.assertEqual(40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28, size)
        self.api.SendInput.assert_called_once()

    def test_pickup_parks_cursor_only_after_wait(self) -> None:
        from wow_bobber_vision.pickup_timing import FishingRound, PickupTiming

        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                timing = PickupTiming.__new__(PickupTiming)
                timing.pickup = Mock()
                timing.pickup.click.return_value = (-800, 140)
                timing.pickup.stopped.wait.return_value = interrupted
                timing.pickup.park_cursor.return_value = (-1, 599)
                timing.desktop = self.desktop
                timing.sample_rate = 16_000
                timing.recorder = SimpleNamespace(current_sample=32_000)
                timing.round = FishingRound("first", self.window, 0, self.deadline, point=(200, 90))
                timing._write = Mock()

                timing._execute_pickup(timing.round, 32_000)

                self.assertEqual(call.stopped.wait(0.5), timing.pickup.mock_calls[1])
                self.assertEqual("click", timing.pickup.mock_calls[0][0])
                if interrupted:
                    timing.pickup.park_cursor.assert_not_called()
                    self.assertEqual("emergency_stop", timing.last_finish_reason)
                else:
                    self.assertEqual(call.park_cursor(self.window), timing.pickup.mock_calls[2])
                    self.assertEqual("pickup_sent", timing.last_finish_reason)
                self.assertIsNone(timing.round)

    def test_park_cursor_uses_last_pixel_inside_game_client(self) -> None:
        from wow_bobber_vision.windows_pickup import PickupBlocked

        self.assertEqual((-1, 599), self.pickup.park_cursor(self.window))
        self.api.SetCursorPos.assert_called_once_with(-1, 599)
        self.api.SetCursorPos.reset_mock()
        self.desktop.foreground_window.return_value = None
        with self.assertRaises(PickupBlocked):
            self.pickup.park_cursor(self.window)
        self.api.SetCursorPos.assert_not_called()
        self.api.SendInput.assert_not_called()

    def test_cast_sends_configured_key_and_stops_on_focus_loss(self) -> None:
        from wow_bobber_vision.windows_pickup import PickupBlocked, cast_key

        key = cast_key("f8")
        self.pickup.cast(self.window, key)
        self.api.MapVirtualKeyW.assert_called_once_with(0x77, 0)
        count, events, _ = self.api.SendInput.call_args.args
        self.assertEqual(2, count)
        self.assertEqual([1, 1], [entry.type for entry in events])
        self.assertEqual([0x42, 0x42], [entry.keyboard.scan_code for entry in events])
        self.assertEqual([0x0008, 0x000A], [entry.keyboard.flags for entry in events])
        self.api.SendInput.reset_mock()
        self.desktop.foreground_window.side_effect = [self.window, None]
        with self.assertRaises(PickupBlocked):
            self.pickup.cast(self.window, key)
        self.api.SendInput.assert_not_called()

    def test_cast_middle_clicks_at_current_cursor_position(self) -> None:
        from wow_bobber_vision.windows_pickup import cast_key

        self._cursor_at(-800, 140)
        self.pickup.cast(self.window, cast_key("Middle"))

        self.api.SendInput.assert_called_once()
        count, events, _ = self.api.SendInput.call_args.args
        self.assertEqual(2, count)
        self.assertEqual([0, 0], [entry.type for entry in events])
        self.assertEqual([0x0020, 0x0040], [entry.mouse.flags for entry in events])
        self.api.SetCursorPos.assert_not_called()
        self.api.MapVirtualKeyW.assert_not_called()

    def test_cast_middle_blocks_cursor_outside_or_over_another_window(self) -> None:
        from wow_bobber_vision.windows_pickup import PickupBlocked, cast_key

        self._cursor_at(0, 140)
        with self.assertRaisesRegex(PickupBlocked, "请将鼠标移到游戏画面内"):
            self.pickup.cast(self.window, cast_key("middle"))

        self._cursor_at(-800, 140)
        self.api.GetAncestor.return_value = 12
        with self.assertRaises(PickupBlocked):
            self.pickup.cast(self.window, cast_key("middle"))
        self.api.SendInput.assert_not_called()

    def test_foreground_change_after_cursor_move_sends_no_click(self) -> None:
        from wow_bobber_vision.windows_pickup import PickupBlocked

        self.desktop.foreground_window.side_effect = [self.window, None]
        with self.assertRaises(PickupBlocked):
            self.pickup.click(self.window, (200, 90), self.deadline)
        self.api.SetCursorPos.assert_called_once()
        self.api.SendInput.assert_not_called()

    def test_emergency_stop_and_occluded_point_block_the_click(self) -> None:
        from wow_bobber_vision.windows_pickup import PickupBlocked

        self.pickup.stopped.set()
        with self.assertRaises(PickupBlocked):
            self.pickup.click(self.window, (200, 90), self.deadline)
        self.pickup.stopped.clear()
        self.api.GetAncestor.return_value = 12
        with self.assertRaises(PickupBlocked):
            self.pickup.click(self.window, (200, 90), self.deadline)
        self.api.SetCursorPos.assert_not_called()
        self.api.SendInput.assert_not_called()
