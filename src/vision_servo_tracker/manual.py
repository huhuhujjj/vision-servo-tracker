"""Windows 端云台控制：摄像头画面、目标识别与点选、WASD 手动控制和可选的自动跟随。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.parse

from .follow import Follower, PersonTracker
from .gamepad import NEUTRAL, XInputPad
from .stream import NetworkCamera
from .target_lock import TargetLock, TargetState
from .vision import VisionWorker, yolo_detector

RECEIVER = Path(__file__).with_name("servo.py")
REMOTE_DIR = "vision-servo-manual"
TICK_MS = 50
VIDEO_STALE_S = 0.7
FOLLOW_MAX_AGE_S = 0.3  # 自动跟随不按旧画面运动：超过即停住，超过上一项则关断。
VIEW_WIDTH = 960
FOLLOW_ENDED = {
    "target_lost": "目标丢失，已关闭输出", "target_changed": "目标已更换，已关闭输出",
    "target_released": "目标已解除，已关闭输出", "video_lost": "画面中断，已关闭输出",
    "video_reconnected": "视频重新连接，已关闭输出", "manual": "手动接管，跟随已退出",
    "focus_lost": "窗口失去焦点，跟随已退出", "not_armed": "舵机已停用，跟随已退出",
    "toggled": "跟随已关闭", "no_person": "30 秒没有找到人，已关闭输出",
}


def motion_from_keys(pressed):
    """返回 (pan, tilt) 脉宽方向。A 左转为脉宽增大，W 上仰为脉宽减小。"""
    def held(*names):
        return int(any(name in pressed for name in names))
    return held("a", "left") - held("d", "right"), held("s", "down") - held("w", "up")


# 手柄按键：按下瞬间触发一次。十字键当作 WASD，与键盘同样从慢到快。
PAD_ACTIONS = {"a": "arm", "b": "stop", "x": "toggle_person", "y": "toggle_follow",
               "back": "release_target"}
DPAD_KEYS = {"up": "w", "down": "s", "left": "a", "right": "d"}


def motion_from_stick(stick):
    """摇杆（右正、上正）换成 (pan, tilt)：pan 正为左转，tilt 正为向下。"""
    x, y = stick
    return round(-x, 3) + 0.0, round(-y, 3) + 0.0


PERSON_NOTICE_S = 1.0  # 画面里出现过人之后，提示保留这么久。


def fire_block_reason(*, armed, video_age, following):
    """返回不能发射的原因；None 表示可以。装置只喷空气，画面有人时仅提示。"""
    if not armed:
        return "先启用舵机再发射"
    if video_age > FOLLOW_MAX_AGE_S:
        return "画面中断或过旧，不能发射"
    if following:
        return "自动跟随中不能发射"
    return None


def manual_speed(held_seconds):
    """手动变速：刚按下为最高速度的 25%，按住约 1 秒升到全速。"""
    return min(1.0, 0.25 + 0.75 * max(0.0, held_seconds))


def ssh_base(args):
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
               "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2"]
    if args.identity:
        command += ["-i", str(args.identity), "-o", "IdentitiesOnly=yes"]
    if args.known_hosts:
        path = args.known_hosts.as_posix()
        # 只有含空格时才加引号：Git 自带的 ssh 会拒绝无空格路径上的引号。
        if " " in path:
            path = f'"{path}"'
        command += ["-o", f"UserKnownHostsFile={path}"]
    return command


def receiver_options(args):
    return ["--pan-min", str(args.pan_min), "--pan-max", str(args.pan_max),
            "--tilt-min", str(args.tilt_min), "--tilt-max", str(args.tilt_max),
            "--speed", str(args.speed)]


def control_command(args):
    """控制连接同时转发视频端口；本机端口已被占用时 ssh 只给出警告。"""
    command = ssh_base(args)
    source = urllib.parse.urlsplit(args.source)
    if source.hostname == "127.0.0.1" and source.port:
        command += ["-L", f"127.0.0.1:{source.port}:127.0.0.1:{source.port}"]
    remote = f"python3 -u {REMOTE_DIR}/servo.py " + " ".join(receiver_options(args))
    return command + [args.host, remote]


def upload_receiver(args):
    """每次启动都上传当前版本，避免两端协议不一致。"""
    result = subprocess.run(
        ssh_base(args) + [args.host, f"mkdir -p {REMOTE_DIR} && cat > {REMOTE_DIR}/servo.py"],
        input=RECEIVER.read_bytes(), capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError("无法连接树莓派：" + result.stderr.decode("utf-8", "replace").strip())


class ReceiverLink:
    """与接收端子进程通信。状态超过 1 秒未更新即视为断开。"""
    def __init__(self, command):
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.status = {}
        self.updated = 0.0
        self.error = ""
        self.threads = [threading.Thread(target=target, daemon=True)
                        for target in (self._read_status, self._read_errors)]
        for thread in self.threads:
            thread.start()

    def _read_status(self):
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("event") == "error":
                self.error = message.get("message", "接收端错误")
            elif message.get("event") == "status":
                self.status = message
                self.updated = time.monotonic()

    def _read_errors(self):
        for line in self.process.stderr:
            print(line.rstrip(), file=sys.stderr, flush=True)

    def connected(self):
        return self.process.poll() is None and time.monotonic() - self.updated < 1

    def send(self, command, **values):
        try:
            self.process.stdin.write(json.dumps({"cmd": command, **values}) + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError):
            pass

    def close(self):
        self.send("off")
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
        for thread in self.threads:
            thread.join(timeout=1)


class ManualApp:
    def __init__(self, root, link, vision, *, require_video=True, follower=None, gamepad=None):
        import tkinter as tk

        self.tk = tk
        self.root = root
        self.link = link
        self.vision = vision
        self.require_video = require_video
        self.follower = follower or Follower()
        self.tracker = PersonTracker(self.follower)
        self.lock = TargetLock()
        self.state = TargetState("idle", None, "any")
        self.detections = []
        self.frame_size = (0, 0)
        self.sequence = 0
        self.generation = None
        self.pressed = set()
        self.motion = (0, 0)
        self.held_keys = (0, 0)
        self.gamepad = gamepad
        self.pad_state = None  # 最近一次读到的手柄状态，None 为未连接
        self.pad_buttons = frozenset()
        self.held_since = 0.0
        self.focused = True
        self.frame_at = 0.0
        self.photo = None
        self.message = ""
        self.closed = False
        self.person_at = float("-inf")  # 最近一次在画面里看到人的时间
        self.space_down = False  # 按住空格的自动重复只算一次

        root.title("云台控制")
        # 边框和内边距置零，鼠标坐标才能直接换算成图像坐标。
        self.view = tk.Label(root, bg="black", fg="white", text="等待摄像头画面",
                             width=80, height=20, bd=0, padx=0, pady=0, highlightthickness=0)
        self.view.pack(side="left")
        self.view.bind("<Button-1>", self.click)
        # 控制区放在画面右侧，缩放比例较高的屏幕上也不会超出屏幕高度。
        panel = tk.Frame(root, padx=12, pady=8)
        panel.pack(side="right", fill="y")
        self.status = tk.Label(panel, font=("Microsoft YaHei UI", 10), width=26, height=8,
                               justify="left", anchor="nw", wraplength=240)
        self.status.pack()
        buttons = {}
        for name, text, action in (("fire", "发射 0.5 秒 (空格)", self.fire),
                                   ("arm", "启用舵机 (Enter)", self.arm),
                                   ("stop", "停止 (Esc)", self.stop),
                                   ("person", "开启自动追人 (G)", self.toggle_person),
                                   ("follow", "开启点选跟随 (F)", self.toggle_follow),
                                   ("release", "解除目标 (R)", self.release_target)):
            buttons[name] = tk.Button(panel, text=text, command=action, width=20, takefocus=0)
            buttons[name].pack(pady=2)
        self.follow_button = buttons["follow"]
        self.fire_button = buttons["fire"]
        self.person_button = buttons["person"]

        pad = tk.Frame(panel)
        pad.pack(pady=4)
        self.pad = {}
        for key, text, row, column in (("w", "W\n▲", 0, 1), ("a", "A\n◀", 1, 0),
                                       ("s", "S\n▼", 1, 1), ("d", "D\n▶", 1, 2)):
            button = tk.Button(pad, text=text, width=5, height=2, takefocus=0,
                               font=("Microsoft YaHei UI", 12, "bold"))
            button.grid(row=row, column=column, padx=2, pady=2)
            button.bind("<ButtonPress-1>", lambda _event, name=key: self.press(name))
            button.bind("<ButtonRelease-1>", lambda _event, name=key: self.release(name))
            self.pad[key] = button
        self.idle_color = self.pad["w"].cget("bg")

        tk.Label(panel, justify="left", wraplength=240,
                 text="G 追人；点框后按 F 跟随。WASD 移动。\n空格发射 0.5 秒，Esc 停止，Q 退出。\n手柄：左摇杆/十字键移动，A 启用，B 停止，\nX 追人，Y 点选跟随，View 解除目标。\n首次启用时两轴立即转到 1500 µs。").pack()

        root.bind("<KeyPress>", self.key_down)
        root.bind("<KeyRelease>", self.key_up)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def video_ok(self):
        return time.monotonic() - self.frame_at < VIDEO_STALE_S

    def arm(self):
        if self.link.connected() and (self.video_ok() or not self.require_video):
            self.pressed.clear()
            self.message = ""
            self.link.send("arm")

    def fire_blocked(self):
        now = time.monotonic()
        return fire_block_reason(
            armed=self.link.connected() and bool(self.link.status.get("armed")),
            video_age=now - self.frame_at, following=self.following)

    def fire(self):
        reason = self.fire_blocked()
        if reason:
            self.message = reason
            return
        self.message = ""
        self.link.send("fire")

    def stop(self):
        self.pressed.clear()
        self.follower.disengage()
        self.tracker.stop()
        self.message = ""
        self.link.send("off")

    @property
    def following(self):
        return self.follower.engaged or self.tracker.active

    def end_follow(self, reason, *, output_off):
        self.follower.disengage()
        self.tracker.stop()
        self.message = FOLLOW_ENDED[reason]
        if output_off:
            self.link.send("off")

    def ready_to_follow(self):
        if not (self.link.connected() and self.link.status.get("armed")):
            self.message = "先启用舵机，再开启跟随"
        elif not self.video_ok():
            self.message = "画面中断，无法开启跟随"
        else:
            return True
        return False

    def toggle_follow(self):
        if self.follower.engaged:
            self.end_follow("toggled", output_off=False)
            return
        if not self.ready_to_follow():
            return
        status = self.link.status
        if not self.follower.engage(self.state, status["pan_us"], status["tilt_us"]):
            self.message = "先点击一个可见目标"
            return
        self.tracker.stop()  # 两种跟随方式只能开一个。
        self.message = ""

    def toggle_person(self):
        if self.tracker.active:
            self.end_follow("toggled", output_off=False)
            return
        if not self.ready_to_follow():
            return
        status = self.link.status
        self.follower.disengage()
        if self.state.class_name != "person":
            self.release_target()
        self.tracker.start(status["pan_us"], status["tilt_us"], time.monotonic())
        self.message = ""

    def observe(self):
        width, height = self.frame_size
        if width:
            self.state = self.lock.observe(self.detections, width, height)

    def click(self, event):
        width = self.frame_size[0]
        if not width or not self.video_ok():
            return
        self.root.focus_set()
        scale = width / VIEW_WIDTH
        if self.lock.select_at(self.detections, event.x * scale, event.y * scale):
            self.message = ""
            self.observe()

    def release_target(self):
        self.lock.release()
        self.observe()

    def press(self, key):
        self.root.focus_set()  # 从其他窗口直接点过来时，保证松键和失焦判断有效。
        self.pressed.add(key)

    def release(self, key):
        self.pressed.discard(key)

    def highlight(self):
        pan, tilt = self.motion
        active = {"a": pan > 0, "d": pan < 0, "w": tilt < 0, "s": tilt > 0}
        for key, button in self.pad.items():
            color = "#7bd88f" if active[key] else self.idle_color
            # Windows 上鼠标按住时显示 activebackground，两个颜色要一起改。
            button.configure(bg=color, activebackground=color)
        firing = bool(self.link.status.get("firing"))
        color = "#ff9d5c" if firing else self.idle_color
        self.fire_button.configure(text="发射中…" if firing else "发射 0.5 秒 (空格)",
                                   bg=color, activebackground=color)
        for button, on, name in ((self.person_button, self.tracker.active, "自动追人 (G)"),
                                 (self.follow_button, self.follower.engaged, "点选跟随 (F)")):
            color = "#7bd88f" if on else self.idle_color
            button.configure(text=("关闭" if on else "开启") + name,
                             bg=color, activebackground=color)

    def key_down(self, event):
        key = event.keysym.lower()
        if key == "return":
            self.arm()
        elif key == "space":
            if not self.space_down:
                self.space_down = True
                self.fire()
        elif key == "escape":
            self.stop()
        elif key == "f":
            self.toggle_follow()
        elif key == "g":
            self.toggle_person()
        elif key == "r":
            self.release_target()
        elif key == "q":
            self.close()
        else:
            self.pressed.add(key)

    def key_up(self, event):
        if event.keysym.lower() == "space":
            self.space_down = False
        self.pressed.discard(event.keysym.lower())

    def show_frame(self):
        result = self.vision.latest()
        if result is None or result.sequence == self.sequence:
            if self.photo and not self.video_ok():
                self.photo = None
                self.detections = []
                self.view.configure(image="", text="摄像头画面中断", width=80, height=20)
            return
        import cv2

        self.sequence = result.sequence
        if result.generation != self.generation:
            if self.generation is not None:
                if self.following:
                    self.end_follow("video_reconnected", output_off=True)
                self.lock.release()
            self.generation = result.generation
        self.frame_at = result.received_at
        self.detections = result.detections
        height, width = result.frame.shape[:2]
        self.frame_size = (width, height)
        if any(found.class_name == "person" for found in self.detections):
            self.person_at = time.monotonic()
        self.tracker.observe(self.detections)
        self.observe()
        scale = VIEW_WIDTH / width
        frame = cv2.resize(result.frame, (VIEW_WIDTH, round(height * scale)))
        center = (frame.shape[1] // 2, frame.shape[0] // 2)
        cv2.drawMarker(frame, center, (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
        for found in self.detections:
            x1, y1, x2, y2 = (round(value * scale) for value in found.xyxy)
            selected = (self.state.status == "tracking" and found.track_id == self.state.track_id
                        and found.class_name == self.state.class_name)
            color = (0, 255, 255) if selected else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if selected else 1)
            cv2.putText(frame, f"{found.class_name} #{found.track_id}", (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            if selected:
                cv2.line(frame, center, ((x1 + x2) // 2, (y1 + y2) // 2), color, 1)
        encoded, ppm = cv2.imencode(".ppm", frame)
        if encoded:
            self.photo = self.tk.PhotoImage(data=ppm.tobytes(), format="PPM")
            self.view.configure(image=self.photo, text="", width=0, height=0)

    def update_focus(self):
        # 窗口失去焦点时收不到松键事件，直接视为全部松开。
        try:
            self.focused = self.root.focus_displayof() is not None
        except (KeyError, self.tk.TclError):
            self.focused = False
        if not self.focused:
            self.pressed.clear()
            self.space_down = False

    def read_gamepad(self):
        """读取手柄并处理按下的按键。B（停止）不受窗口焦点限制。"""
        self.pad_state = self.gamepad.poll() if self.gamepad else None
        buttons = self.pad_state.buttons if self.pad_state else frozenset()
        new = buttons - self.pad_buttons
        self.pad_buttons = buttons
        for name in ("b",) + tuple(k for k in PAD_ACTIONS if k != "b"):
            if name in new and (name == "b" or self.focused):
                getattr(self, PAD_ACTIONS[name])()

    def pad_input(self):
        """返回 (十字键对应的按键, 摇杆速度)；窗口不在前台时忽略。"""
        pad = self.pad_state if self.pad_state and self.focused else NEUTRAL
        dpad = {key for name, key in DPAD_KEYS.items() if name in pad.buttons}
        return dpad, motion_from_stick(pad.stick)

    def drive(self):
        allowed = self.video_ok() or not self.require_video
        dpad, stick = self.pad_input()
        keys = motion_from_keys(self.pressed | dpad)
        if keys != self.held_keys:  # 换方向或松开后重新从慢速开始。
            self.held_keys = keys
            self.held_since = time.monotonic()
        speed = manual_speed(time.monotonic() - self.held_since)
        manual = tuple(round(k * speed, 3) for k in keys) if keys != (0, 0) else stick
        motion = manual if allowed else (0, 0)
        if self.following:
            status = self.link.status
            if manual != (0, 0):
                self.end_follow("manual", output_off=False)
            elif not self.focused:
                self.end_follow("focus_lost", output_off=False)
            elif not (self.link.connected() and status.get("armed")):
                self.end_follow("not_armed", output_off=False)
            elif not self.video_ok():
                self.end_follow("video_lost", output_off=True)
                motion = (0, 0)
            else:
                now = time.monotonic()
                if self.tracker.active:
                    pan, tilt, found, reason = self.tracker.update(
                        self.state, self.frame_size, status["pan_us"], status["tilt_us"], now)
                    if found:
                        self.lock.select(found)
                        self.observe()
                else:
                    pan, tilt, reason = self.follower.update(
                        self.state, status["pan_us"], status["tilt_us"], now)
                fresh = now - self.frame_at <= FOLLOW_MAX_AGE_S
                motion = (pan, tilt) if fresh else (0, 0)
                if reason:
                    self.end_follow(reason, output_off=True)
        self.motion = motion
        # 同时作为心跳：界面卡住时树莓派会超时关断。
        self.link.send("drive", pan=motion[0], tilt=motion[1])
        if self.link.status.get("firing"):
            reason = self.fire_blocked() or (None if self.focused else "窗口失去焦点，已断开")
            if reason:
                self.message = reason
                self.link.send("cease")

    def describe(self):
        if self.link.error:
            return f"接收端错误：{self.link.error}"
        if not self.link.connected():
            return "舵机连接中或已断开"
        status = self.link.status
        if status.get("armed"):
            label = "舵机已启用"
        else:
            label = {"timeout": "超时已关断，按 Enter 重新启用",
                     "bad_command": "命令异常已关断"}.get(status.get("reason"), "舵机未启用")
        video = "画面正常" if self.video_ok() else "无画面"
        if self.vision.error:
            video = f"识别停止：{self.vision.error}"
        if self.gamepad:
            video += " | 手柄" + ("已连接" if self.pad_state else "未连接")
        target = "未选择"
        if self.state.status != "idle":
            found = "跟踪中" if self.state.status == "tracking" else "丢失"
            target = f"{self.state.class_name} #{self.state.track_id} {found}"
        follow = "关闭"
        if self.tracker.active:
            follow = "追人中" if self.tracker.missing_since is None else "寻找人物…"
        elif self.follower.engaged:
            follow = "点选目标"
        if self.following and self.follower.at_range:
            follow += "（已到范围边缘）"
        near = time.monotonic() - self.person_at < PERSON_NOTICE_S
        notice = "注意：画面里有人" if near else ""
        return "\n".join((label, f"水平 {status.get('pan_us')} µs",
                          f"俯仰 {status.get('tilt_us')} µs", video,
                          f"目标：{target}", f"自动跟随：{follow}", self.message or notice))

    def tick(self):
        if self.closed:
            return
        self.update_focus()
        self.read_gamepad()
        self.show_frame()
        self.drive()
        self.highlight()
        self.status.configure(text=self.describe())
        self.root.after(TICK_MS, self.tick)

    def close(self):
        if not self.closed:
            self.closed = True
            self.follower.disengage()
            self.tracker.stop()
            self.link.send("off")
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="树莓派 SSH 地址，如 user@192.168.1.2（需要密钥登录）")
    parser.add_argument("--identity", type=Path, help="SSH 私钥路径")
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--source", default="http://127.0.0.1:8080/stream")
    parser.add_argument("--simulate", action="store_true", help="在本机模拟舵机，不连接树莓派控制")
    parser.add_argument("--pan-min", type=int, default=1450)
    parser.add_argument("--pan-max", type=int, default=1550)
    parser.add_argument("--tilt-min", type=int, default=1450)
    parser.add_argument("--tilt-max", type=int, default=1550)
    parser.add_argument("--speed", type=float, default=80.0, help="微秒/秒")
    parser.add_argument("--model", type=Path, default=Path("models/yolo26n.pt"))
    parser.add_argument("--no-vision", action="store_true", help="只显示画面，不加载识别模型")
    parser.add_argument("--no-gamepad", action="store_true", help="不读取手柄")
    parser.add_argument("--device", default="0", help="0 为 CUDA，cpu 为处理器")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--follow-range", type=int, default=300,
                        help="自动跟随相对开启位置的最大脉宽偏移")
    parser.add_argument("--follow-pan-range", type=int,
                        help="单独设置左右的跟随范围，默认同 --follow-range")
    parser.add_argument("--follow-deadzone", type=float, default=0.03,
                        help="偏差小于半宽/半高的这个比例时不动；来回摆动时调大")
    args = parser.parse_args(argv)
    if not args.simulate and not args.host:
        parser.error("需要 --host，或使用 --simulate")

    import tkinter as tk

    link = vision = None
    try:
        follower = Follower(range_us=args.follow_range, pan_range_us=args.follow_pan_range,
                            deadzone=args.follow_deadzone)
        detect = None
        if not args.no_vision:
            if not args.model.is_file():
                raise ValueError(f"找不到模型：{args.model}，可加 --no-vision")
            print("正在加载识别模型…", flush=True)
            detect = yolo_detector(args.model.resolve(), args.device, args.imgsz, args.conf)
        vision = VisionWorker(NetworkCamera(args.source), detect)
        if args.simulate:
            command = [sys.executable, "-u", str(RECEIVER), "--fake", *receiver_options(args)]
        else:
            upload_receiver(args)
            command = control_command(args)
        link = ReceiverLink(command)
        root = tk.Tk()
        app = ManualApp(root, link, vision, require_video=not args.simulate, follower=follower,
                        gamepad=None if args.no_gamepad else XInputPad())
        app.tick()
        root.mainloop()
        return 0
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"启动失败：{exc}")
        return 1
    finally:
        if link:
            link.close()
        if vision:
            vision.close()


if __name__ == "__main__":
    raise SystemExit(main())
