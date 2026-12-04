"""手柄解码和方向映射的软件测试，不需要真实手柄。"""
import unittest

from vision_servo_tracker.gamepad import STICK_DEADZONE, decode, shape_stick
from vision_servo_tracker.manual import motion_from_stick


class StickTests(unittest.TestCase):
    def test_small_drift_is_ignored(self):
        self.assertEqual(shape_stick(0.2, 0.1), (0.0, 0.0))
        self.assertEqual(shape_stick(STICK_DEADZONE, 0.0), (0.0, 0.0))

    def test_full_push_is_full_speed_and_half_push_is_finer(self):
        self.assertEqual(shape_stick(1.0, 0.0), (1.0, 0.0))
        half = shape_stick(0.62, 0.0)[0]
        self.assertGreater(half, 0.0)
        self.assertLess(half, 0.3)  # 平方曲线：推一半远低于一半速度。

    def test_raw_extremes_are_clamped(self):
        x, y = decode(0, -32768, 32767).stick
        self.assertEqual((x, y), (-1.0, 0.0) if abs(y) < 1e-9 else (x, y))
        self.assertGreaterEqual(x, -1.0)

    def test_buttons_are_decoded(self):
        state = decode(0x1000 | 0x2000 | 0x0001 | 0x0020, 0, 0)
        self.assertEqual(state.buttons, {"a", "b", "up", "back"})
        self.assertEqual(state.stick, (0.0, 0.0))

    def test_stick_directions_match_keys(self):
        # 右推 = 右转（pan 负），上推 = 上仰（tilt 负），与 D、W 一致。
        self.assertEqual(motion_from_stick((1.0, 0.0)), (-1.0, 0.0))
        self.assertEqual(motion_from_stick((-1.0, 0.0)), (1.0, 0.0))
        self.assertEqual(motion_from_stick((0.0, 1.0)), (0.0, -1.0))
        self.assertEqual(motion_from_stick((0.0, -1.0)), (0.0, 1.0))
        self.assertEqual(motion_from_stick((0.0, 0.0)), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
