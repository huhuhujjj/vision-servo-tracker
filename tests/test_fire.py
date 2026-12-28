"""发射逻辑的软件测试：不接继电器。"""
import unittest
from unittest.mock import patch

from vision_servo_tracker import servo
from vision_servo_tracker.manual import fire_block_reason

LIMITS = {"pan": (1450, 1550), "tilt": (1450, 1550)}


def armed():
    driver = servo.FakeDriver()
    gimbal = servo.GimbalController(driver, LIMITS)
    gimbal.handle({"cmd": "arm"}, 0.0)
    return driver, gimbal


def beat(gimbal, start, end):
    """按 50ms 心跳推进时间。"""
    now = start
    while now <= end + 1e-9:
        gimbal.handle({"cmd": "drive", "pan": 0, "tilt": 0}, now)
        gimbal.tick(now)
        now += 0.05


class ReceiverFireTests(unittest.TestCase):
    def test_on_for_half_a_second_then_off(self):
        driver, gimbal = armed()
        gimbal.handle({"cmd": "fire"}, 0.0)
        beat(gimbal, 0.0, 0.4)
        self.assertTrue(driver.relay_on)
        self.assertTrue(gimbal.status()["firing"])
        beat(gimbal, 0.45, 0.6)
        self.assertFalse(driver.relay_on)

    def test_repeat_does_not_extend_and_cooldown_applies(self):
        driver, gimbal = armed()
        gimbal.handle({"cmd": "fire"}, 0.0)
        beat(gimbal, 0.0, 0.3)
        gimbal.handle({"cmd": "fire"}, 0.3)
        beat(gimbal, 0.35, 0.6)
        self.assertFalse(driver.relay_on)
        gimbal.handle({"cmd": "fire"}, 1.0)
        self.assertFalse(driver.relay_on)
        beat(gimbal, 0.65, 1.7)
        gimbal.handle({"cmd": "fire"}, 1.7)
        self.assertTrue(driver.relay_on)

    def test_needs_arming(self):
        driver = servo.FakeDriver()
        gimbal = servo.GimbalController(driver, LIMITS)
        gimbal.handle({"cmd": "fire"}, 0.0)
        self.assertFalse(driver.relay_on)

    def test_stop_cease_timeout_and_bad_command_release(self):
        for release in ({"cmd": "off"}, {"cmd": "cease"}, {"cmd": "junk"}):
            with self.subTest(release=release):
                driver, gimbal = armed()
                gimbal.handle({"cmd": "fire"}, 0.0)
                gimbal.handle(release, 0.1)
                self.assertFalse(driver.relay_on)
        driver, gimbal = armed()
        gimbal.handle({"cmd": "fire"}, 0.0)
        gimbal.tick(0.6)  # 超过 0.5 秒没有心跳
        self.assertEqual((driver.relay_on, gimbal.reason), (False, "timeout"))

    def test_hardware_driver_schedules_independent_release(self):
        driver = servo.PCA9685Driver.__new__(servo.PCA9685Driver)
        with patch.object(servo.subprocess, "Popen") as popen, \
                patch.object(servo.subprocess, "run") as run:
            driver.relay(True)
            self.assertIn("pinctrl set 17 op dl", popen.call_args.args[0][2])
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertEqual(run.call_args.args[0], ["pinctrl", "set", "17", "op", "dh"])
            popen.reset_mock()
            driver.relay(False)
            popen.assert_not_called()
            self.assertEqual(run.call_args.args[0][-1], "dl")


class InterlockTests(unittest.TestCase):
    def reason(self, **changes):
        state = dict(armed=True, video_age=0.05, following=False)
        state.update(changes)
        return fire_block_reason(**state)

    def test_allowed_only_when_every_condition_holds(self):
        self.assertIsNone(self.reason())
        for change in ({"armed": False}, {"video_age": 0.5}, {"following": True}):
            with self.subTest(change=change):
                self.assertIsNotNone(self.reason(**change))


if __name__ == "__main__":
    unittest.main()
