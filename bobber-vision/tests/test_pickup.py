import ctypes
import sys
import time
import unittest
from unittest.mock import Mock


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
        self.api.GetCursorPos.side_effect = self._read_cursor
        self.pickup = WindowsPickup(self.desktop)
        self.deadline = time.monotonic_ns() + 1_000_000_000

    def _read_cursor(self, point) -> int:
        point._obj.x, point._obj.y = self.api.SetCursorPos.call_args.args
        return 1

    def test_click_uses_physical_screen_point_and_one_right_button_pair(self) -> None:
        self.assertEqual((-800, 140), self.pickup.click(self.window, (200, 90), self.deadline))
        count, events, size = self.api.SendInput.call_args.args
        self.assertEqual(2, count)
        self.assertEqual([0x0008, 0x0010], [entry.mouse.flags for entry in events])
        self.assertEqual(40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28, size)
        self.api.SendInput.assert_called_once()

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
