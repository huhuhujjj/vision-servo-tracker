"""自动跟随与识别线程的软件测试，不访问硬件、不加载模型。"""
import time
import unittest

from vision_servo_tracker import servo
from vision_servo_tracker.follow import Follower, PersonTracker
from vision_servo_tracker.target_lock import Detection, TargetState
from vision_servo_tracker.vision import VisionWorker


def seen(offset=(0.5, 0.5), track_id=3, name="person"):
    return TargetState("tracking", track_id, name, offset_normalized=offset)


LOST = TargetState("lost", 3, "person")


def engaged(**options):
    follower = Follower(**options)
    assert follower.engage(seen(), 1500, 1500)
    return follower


class FollowerTests(unittest.TestCase):
    def test_nothing_moves_until_engaged_on_a_visible_target(self):
        follower = Follower()
        self.assertEqual(follower.update(seen(), 1500, 1500, 0.0), (0, 0, None))
        self.assertFalse(follower.engage(LOST, 1500, 1500))
        self.assertFalse(follower.engage(TargetState("idle", None, "any"), 1500, 1500))
        self.assertFalse(follower.engaged)

    def test_direction_matches_manual_keys(self):
        # 目标在右上：向右为 pan 负，向上为 tilt 负。
        pan, tilt, reason = engaged().update(seen((0.5, 0.5)), 1500, 1500, 0.0)
        self.assertEqual((pan, tilt, reason), (-0.725, -0.5, None))
        pan, tilt, _ = engaged().update(seen((-1.0, -1.0)), 1500, 1500, 0.0)
        self.assertEqual((pan, tilt), (1.0, 0.5))

    def test_speed_rises_faster_than_distance_from_center(self):
        near, middle, far = (engaged().update(seen((-x, 0.0)), 1500, 1500, 0.0)[0]
                             for x in (0.1, 0.3, 0.6))
        self.assertLess(near, middle)
        self.assertLess(middle, far)
        self.assertGreater(far, near * 6)  # 偏差 6 倍，速度超过 6 倍。

    def test_deadzone_holds_still(self):
        self.assertEqual(engaged().update(seen((0.02, -0.02)), 1500, 1500, 0.0), (0.0, 0.0, None))
        self.assertNotEqual(engaged().update(seen((0.05, -0.05)), 1500, 1500, 0.0)[:2], (0.0, 0.0))

    def test_range_is_relative_to_where_following_started(self):
        follower = engaged(range_us=100)
        self.assertEqual(follower.update(seen((0.9, 0.0)), 1400, 1500, 0.0)[0], 0.0)
        self.assertTrue(follower.at_range)
        self.assertEqual(follower.update(seen((-0.9, 0.0)), 1400, 1500, 0.1)[0], 1.0)

    def test_pan_range_can_be_wider_than_tilt_range(self):
        follower = engaged(range_us=100, pan_range_us=2000)
        # 左右已偏离开启位置 900 仍可继续，俯仰超过 100 就停。
        self.assertEqual(follower.update(seen((0.9, 0.9)), 600, 1400, 0.0)[:2], (-1.0, 0.0))

    def test_lost_stops_at_once_and_asks_for_output_off_later(self):
        follower = engaged()
        self.assertEqual(follower.update(LOST, 1500, 1500, 10.0), (0, 0, None))
        self.assertEqual(follower.update(LOST, 1500, 1500, 10.9), (0, 0, None))
        self.assertEqual(follower.update(LOST, 1500, 1500, 11.0), (0, 0, "target_lost"))

    def test_changed_or_released_target_stops(self):
        for state, reason in ((seen(track_id=4), "target_changed"),
                              (seen(name="cup"), "target_changed"),
                              (TargetState("idle", None, "any"), "target_released")):
            with self.subTest(reason=reason):
                self.assertEqual(engaged().update(state, 1500, 1500, 0.0), (0, 0, reason))

    def test_receiver_accepts_fractional_speed_only_within_range(self):
        driver = servo.FakeDriver()
        gimbal = servo.GimbalController(driver, {"pan": (1450, 1550), "tilt": (1450, 1550)},
                                        speed_us_s=100)
        gimbal.handle({"cmd": "arm"}, 0.0)
        gimbal.handle({"cmd": "drive", "pan": 0.5, "tilt": -0.5}, 0.0)
        gimbal.tick(0.04)
        self.assertEqual((gimbal.position["pan"], gimbal.position["tilt"]), (1502.0, 1498.0))
        for value in (1.5, float("nan"), float("inf"), "1"):
            with self.subTest(value=value):
                gimbal.handle({"cmd": "arm"}, 1.0)
                gimbal.handle({"cmd": "drive", "pan": value, "tilt": 0}, 1.0)
                self.assertFalse(gimbal.armed)


def person(track_id=1, box=(40, 20, 60, 80), confidence=0.9, name="person"):
    return Detection(track_id, name, box, confidence)


def tracking(box):
    return TargetState("tracking", 1, "person", box=box, offset_normalized=(0.0, 0.0))


class PersonTrackerTests(unittest.TestCase):
    IDLE = TargetState("idle", None, "any")

    def started(self):
        tracker = PersonTracker(Follower(range_us=100))
        tracker.start(1500, 1500, 0.0)
        return tracker

    def update(self, tracker, state, now, pan=1500, tilt=1500):
        return tracker.update(state, (100, 100), pan, tilt, now)

    def test_picks_largest_confirmed_confident_person(self):
        tracker = self.started()
        frame = [person(1, (0, 0, 20, 40)), person(2, (0, 0, 50, 90)),
                 person(3, (0, 0, 99, 99), confidence=0.3),
                 person(4, (0, 0, 100, 100), name="chair")]
        for count in range(3):
            self.assertIsNone(self.update(tracker, self.IDLE, 0.1)[2], count)
            tracker.observe(frame)
        self.assertEqual(self.update(tracker, self.IDLE, 0.1)[2].track_id, 2)

    def test_flickering_person_is_not_selected(self):
        tracker = self.started()
        for frame in ([person()], [person()], [], [person()], [person()]):
            tracker.observe(frame)
            self.assertIsNone(self.update(tracker, self.IDLE, 0.1)[2])

    def test_aims_at_box_center(self):
        tracker = self.started()
        # 框在画面右侧，框中心正好在中心高度：只需水平转动。
        pan, tilt, _, _ = self.update(tracker, tracking((70, 35, 90, 65)), 0.1)
        self.assertEqual((pan, tilt), (-0.96, 0.0))
        # 框中心偏上时向上转（tilt 为负）。
        self.assertLess(self.update(tracker, tracking((40, 20, 60, 50)), 0.2)[1], 0)

    def test_holds_when_lost_then_switches_after_delay(self):
        tracker = self.started()
        self.update(tracker, tracking((40, 20, 60, 80)), 1.0)
        for _ in range(3):
            tracker.observe([person(5)])
        lost = TargetState("lost", 1, "person")
        self.assertEqual(self.update(tracker, lost, 2.0), (0, 0, None, None))
        self.assertEqual(self.update(tracker, lost, 2.9), (0, 0, None, None))
        self.assertEqual(self.update(tracker, lost, 3.0)[2].track_id, 5)

    def test_gives_up_after_long_absence(self):
        tracker = self.started()
        self.assertIsNone(self.update(tracker, self.IDLE, 29.0)[3])
        self.assertEqual(self.update(tracker, self.IDLE, 30.0)[3], "no_person")

    def test_range_stays_anchored_to_start_position(self):
        tracker = self.started()
        pan = self.update(tracker, tracking((0, 41, 20, 71)), 0.1, pan=1600)[0]
        self.assertEqual(pan, 0.0)
        self.assertTrue(tracker.follower.at_range)


class FakeCamera:
    def __init__(self):
        self.generation = 1
        self.received_at = 0.0
        self.released = False
        self.frames = 0

    def read(self):
        time.sleep(0.005)
        self.frames += 1
        if self.frames == 5:
            self.generation = 2
        self.received_at = time.monotonic()
        return True, self.frames

    def release(self):
        self.released = True


class VisionWorkerTests(unittest.TestCase):
    def wait_for(self, condition):
        deadline = time.monotonic() + 3
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)

    def test_publishes_results_and_flags_new_streams(self):
        camera, flags = FakeCamera(), []

        def detect(frame, new_stream):
            flags.append(new_stream)
            return [frame]

        worker = VisionWorker(camera, detect)
        self.wait_for(lambda: len(flags) >= 8)
        result = worker.latest()
        worker.close()
        self.assertEqual(flags[:8], [True, False, False, False, True, False, False, False])
        self.assertEqual(result.detections, [result.frame])
        self.assertTrue(camera.released)

    def test_detector_failure_is_reported(self):
        def detect(_frame, _new):
            raise RuntimeError("boom")

        worker = VisionWorker(FakeCamera(), detect)
        self.wait_for(lambda: worker.error)
        worker.close()
        self.assertIn("boom", worker.error)
        self.assertIsNone(worker.latest())


if __name__ == "__main__":
    unittest.main()
