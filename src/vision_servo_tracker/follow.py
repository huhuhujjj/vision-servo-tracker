"""把选中目标的画面偏差换成两轴速度比例。不访问硬件。

方向来自实机确认（画面未镜像）：pan 正值向左，tilt 正值向下。
"""
import math

from .target_lock import TargetState


class Follower:
    """只跟随开启时的那个目标；丢失先停住，持续丢失则要求关闭输出。"""
    # 俯仰视场更窄、还要扛重力，最高速度减半，避免上下过冲。
    PAN_MAX_SPEED = 1.0
    TILT_MAX_SPEED = 0.5

    def __init__(self, *, gain=0.7, boost=1.5, deadzone=0.03, range_us=300, pan_range_us=None,
                 lost_timeout=1.0):
        if not 0 <= deadzone < 0.5:
            raise ValueError("死区须在 0..0.5")
        pan_range_us = range_us if pan_range_us is None else pan_range_us
        if not all(20 <= value <= 2000 for value in (range_us, pan_range_us)):
            raise ValueError("跟随范围须在 20..2000 微秒")
        self.gain = gain
        self.boost = boost
        self.deadzone = deadzone
        self.pan_range_us = pan_range_us
        self.tilt_range_us = range_us
        self.lost_timeout = lost_timeout
        self.disengage()

    @property
    def engaged(self):
        return self.identity is not None

    def disengage(self):
        self.identity = None
        self.start = (0, 0)
        self.lost_since = None
        self.at_range = False

    def engage(self, state: TargetState, pan_us, tilt_us):
        if state.status != "tracking" or state.track_id is None:
            return False
        self.disengage()
        self.identity = (state.track_id, state.class_name)
        self.start = (pan_us, tilt_us)
        return True

    def speed(self, error):
        """变速曲线：离中心越远，单位偏差换来的速度越高；靠近时自然放慢。"""
        size = abs(error)
        return math.copysign(min(1.0, size * (self.gain + self.boost * size)), error)

    def axis(self, error, current, start, limit, max_speed):
        if abs(error) <= self.deadzone:
            return 0.0
        value = max(-max_speed, min(max_speed, self.speed(error)))
        # 自动运动只允许在开启位置附近，手动限位再宽也不会一路走到头。
        if (value > 0 and current >= start + limit) or (value < 0 and current <= start - limit):
            self.at_range = True
            return 0.0
        return round(value, 3)

    def update(self, state: TargetState, pan_us, tilt_us, now):
        """返回 (pan, tilt, stop_reason)；stop_reason 非空时应关闭输出。"""
        if not self.engaged:
            return 0, 0, None
        if state.status == "idle":
            return 0, 0, "target_released"
        if (state.track_id, state.class_name) != self.identity:
            return 0, 0, "target_changed"
        offset = state.offset_normalized
        if state.status != "tracking" or offset is None or not all(map(math.isfinite, offset)):
            if self.lost_since is None:
                self.lost_since = now
            return 0, 0, "target_lost" if now - self.lost_since >= self.lost_timeout else None
        self.lost_since = None
        self.at_range = False
        dx, dy = offset  # 右正、上正
        return (*self.velocity(dx, dy, pan_us, tilt_us, self.start), None)

    def velocity(self, dx, dy, pan_us, tilt_us, start):
        """画面偏差（右正、上正）换成两轴速度比例。"""
        return (self.axis(-dx, pan_us, start[0], self.pan_range_us, self.PAN_MAX_SPEED),
                self.axis(-dy, tilt_us, start[1], self.tilt_range_us, self.TILT_MAX_SPEED))


class PersonTracker:
    """自动追人：自己选人，丢失后停住等待，稍后改选其他人。

    与点选跟随不同，丢失目标时保持舵机输出；长时间没有人才要求关闭。
    活动范围始终以开启时的位置为中心，换目标不会让范围漂移。
    """
    def __init__(self, follower, *, min_confidence=0.5, confirm_frames=3,
                 switch_after=1.0, give_up_after=30.0):
        self.follower = follower
        self.min_confidence = min_confidence
        self.confirm_frames = confirm_frames
        self.switch_after = switch_after
        self.give_up_after = give_up_after
        self.stop()

    def start(self, pan_us, tilt_us, now):
        self.stop()
        self.active = True
        self.anchor = (pan_us, tilt_us)
        self.missing_since = now

    def stop(self):
        self.active = False
        self.anchor = (0, 0)
        self.missing_since = None
        self.seen = {}
        self.follower.at_range = False

    def observe(self, detections):
        """每个新画面调用一次；连续出现几帧的人才可被自动选中。"""
        self.seen = {d.track_id: (self.seen.get(d.track_id, (0, None))[0] + 1, d)
                     for d in detections
                     if d.class_name == "person" and d.valid
                     and d.confidence >= self.min_confidence}

    def candidate(self):
        """已确认的人里取框最大的一个，通常是离镜头最近的人。"""
        ready = [d for count, d in self.seen.values() if count >= self.confirm_frames]
        return max(ready, default=None, key=lambda d: (
            (d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1])))

    def update(self, state, size, pan_us, tilt_us, now):
        """返回 (pan, tilt, select, stop_reason)；select 是应改选的检测。"""
        if not self.active:
            return 0, 0, None, None
        width, height = size
        if state.status == "tracking" and state.class_name == "person" and width and height:
            self.missing_since = None
            self.follower.at_range = False
            x1, y1, x2, y2 = state.box  # 瞄准框的正中心。
            dx = ((x1 + x2) / 2 - width / 2) / (width / 2)
            dy = (height / 2 - (y1 + y2) / 2) / (height / 2)
            return (*self.follower.velocity(dx, dy, pan_us, tilt_us, self.anchor), None, None)
        if self.missing_since is None:
            self.missing_since = now
        missing = now - self.missing_since
        found = self.candidate()
        if found and (state.status == "idle" or missing >= self.switch_after):
            return 0, 0, found, None
        return 0, 0, None, "no_person" if missing >= self.give_up_after else None
