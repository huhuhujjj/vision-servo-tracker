"""手动云台控制的软件测试，使用假舵机，不访问硬件。"""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, mock_open, patch

from vision_servo_tracker import servo
from vision_servo_tracker.manual import control_command, manual_speed, motion_from_keys

LIMITS = {"pan": (1450, 1550), "tilt": (1450, 1550)}
DRIVE = {"cmd": "drive", "pan": 1, "tilt": -1}


def controller():
    driver = servo.FakeDriver()
    return driver, servo.GimbalController(driver, LIMITS, speed_us_s=100, timeout_s=0.5)


class ControllerTests(unittest.TestCase):
    def test_no_output_until_armed(self):
        driver, gimbal = controller()
        gimbal.handle(DRIVE, 1.0)
        gimbal.tick(1.02)
        self.assertEqual(driver.outputs, {})
        gimbal.handle({"cmd": "arm"}, 2.0)
        self.assertEqual(driver.outputs, {11: 1500, 15: 1500})

    def test_speed_limited_and_clamped(self):
        driver, gimbal = controller()
        gimbal.handle({"cmd": "arm"}, 0.0)
        gimbal.handle(DRIVE, 0.0)
        gimbal.tick(0.02)
        self.assertEqual(driver.outputs, {11: 1502, 15: 1498})
        for index in range(2, 100):
            now = index * 0.02
            gimbal.handle(DRIVE, now)
            gimbal.tick(now)
        self.assertEqual(driver.outputs, {11: 1550, 15: 1450})

    def test_long_pause_cannot_jump(self):
        driver, gimbal = controller()
        gimbal.handle({"cmd": "arm"}, 0.0)
        gimbal.handle(DRIVE, 0.4)
        gimbal.tick(0.4)
        self.assertEqual(driver.outputs[11], 1505)

    def test_timeout_turns_off_and_late_commands_do_not_rearm(self):
        driver, gimbal = controller()
        gimbal.handle({"cmd": "arm"}, 0.0)
        gimbal.tick(0.6)
        self.assertEqual((driver.outputs, gimbal.reason), ({}, "timeout"))
        gimbal.handle(DRIVE, 0.61)
        gimbal.tick(0.62)
        self.assertEqual(driver.outputs, {})

    def test_rearm_resumes_last_commanded_position(self):
        driver, gimbal = controller()
        gimbal.handle({"cmd": "arm"}, 0.0)
        gimbal.handle(DRIVE, 0.0)
        gimbal.tick(0.05)
        gimbal.handle({"cmd": "off"}, 0.06)
        self.assertEqual(driver.outputs, {})
        gimbal.handle({"cmd": "arm"}, 1.0)
        self.assertEqual(driver.outputs, {11: 1505, 15: 1495})

    def test_bad_commands_turn_off(self):
        for message in (None, [], {"cmd": "jump"}, {"cmd": "drive", "pan": 5, "tilt": 0},
                        {"cmd": "drive", "pan": True, "tilt": 0}, {"cmd": "drive"}):
            with self.subTest(message=message):
                driver, gimbal = controller()
                gimbal.handle({"cmd": "arm"}, 0.0)
                gimbal.handle(message, 0.1)
                self.assertEqual((driver.outputs, gimbal.armed), ({}, False))

    def test_unsafe_limits_are_rejected(self):
        for limits in ((400, 1550), (1450, 2600), (1510, 1550)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                servo.GimbalController(servo.FakeDriver(), {"pan": limits, "tilt": (1450, 1550)})


class FakeBus:
    """按寄存器模拟 PCA9685 的上电默认值和自增写入。"""
    def __init__(self):
        self.registers = {0x00: 0x11, 0x01: 0x04, 0xFE: 30}
        self.registers.update({0x09 + 4 * channel: 0x10 for channel in range(16)})
        self.pointer = 0

    def write(self, _fd, data):
        self.pointer = data[0]
        for offset, value in enumerate(data[1:]):
            self.registers[data[0] + offset] = value
        return len(data)

    def read(self, _fd, _length):
        return bytes([self.registers.get(self.pointer, 0)])

    def channel(self, number):
        return [self.registers.get(0x06 + 4 * number + i, 0) for i in range(4)]


class DriverTests(unittest.TestCase):
    def open_driver(self, bus):
        for target, value in (("os.open", MagicMock(return_value=3)), ("os.write", bus.write),
                              ("os.read", bus.read), ("os.close", MagicMock())):
            patcher = patch(f"vision_servo_tracker.servo.{target}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        with patch.dict(sys.modules, {"fcntl": MagicMock()}), patch("builtins.open", mock_open()), \
                patch.object(servo.subprocess, "run"):
            return servo.PCA9685Driver()

    def test_registers_for_pulse_and_off(self):
        bus = FakeBus()
        driver = self.open_driver(bus)
        self.assertEqual(bus.registers[0xFE], 121)
        self.assertEqual(bus.registers[0x00] & 0x30, 0x20)  # 已唤醒并开启自增
        driver.write(11, 1500)
        self.assertEqual(bus.channel(11), [0, 0, 307 & 0xFF, 307 >> 8])
        driver.off(11)
        self.assertEqual(bus.channel(11)[3], 0x10)

    def test_refuses_when_another_channel_is_active(self):
        bus = FakeBus()
        bus.registers[0x09] = 0x01
        with self.assertRaises(RuntimeError):
            self.open_driver(bus)
        self.assertEqual(bus.registers[0xFE], 30)


class ProcessTests(unittest.TestCase):
    def test_closing_input_turns_off_and_exits(self):
        result = subprocess.run(
            [sys.executable, "-u", str(Path(servo.__file__)), "--fake"],
            input='{"cmd": "arm"}\n', capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for line in result.stdout.splitlines():
            self.assertEqual(json.loads(line)["event"], "status")


class ClientTests(unittest.TestCase):
    def test_key_directions(self):
        self.assertEqual(motion_from_keys({"w"}), (0, -1))
        self.assertEqual(motion_from_keys({"s"}), (0, 1))
        self.assertEqual(motion_from_keys({"a"}), (1, 0))
        self.assertEqual(motion_from_keys({"d"}), (-1, 0))
        self.assertEqual(motion_from_keys({"left", "up"}), (1, -1))
        self.assertEqual(motion_from_keys({"a", "d", "w", "s"}), (0, 0))

    def test_manual_speed_ramps_up_while_held(self):
        self.assertEqual((manual_speed(0.0), manual_speed(0.5), manual_speed(1.0), manual_speed(9)),
                         (0.25, 0.625, 1.0, 1.0))

    def test_ssh_command_forwards_video_and_passes_limits(self):
        args = Namespace(host="user@pi", identity=None, known_hosts=None,
                         source="http://127.0.0.1:8080/stream", pan_min=1400, pan_max=1600,
                         tilt_min=1450, tilt_max=1550, speed=60.0)
        command = control_command(args)
        self.assertIn("127.0.0.1:8080:127.0.0.1:8080", command)
        self.assertEqual(command[-2], "user@pi")
        self.assertIn("--pan-min 1400 --pan-max 1600", command[-1])


if __name__ == "__main__":
    unittest.main()
