"""树莓派端手动云台接收端。只用标准库，可单独复制到树莓派运行。

标准输入每行一个 JSON 命令，标准输出每行一个 JSON 状态：

    {"cmd": "arm"}                          启用输出
    {"cmd": "drive", "pan": 1, "tilt": 0}   -1..1 的速度比例，正值脉宽增大
    {"cmd": "fire"}                         继电器通电 0.5 秒（须已启用）
    {"cmd": "cease"}                        提前断开继电器
    {"cmd": "off"}                          关闭舵机输出并断开继电器

启用后超过 --timeout 没有收到命令会关闭输出，需要重新启用。
进程被 kill -9 或系统卡死时本程序无法关断 PCA9685，应断开舵机电源。
继电器接 GPIO17（高电平吸合），另有独立的兜底进程在时限后断开它。
"""
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

# 方向来自实机画面：俯仰脉宽增大镜头向下，水平脉宽增大镜头向左。
# 俯仰舵机接 15 通道（早期记录为 8 通道、脉宽增大向上，与现状不符）。
CHANNELS = {"pan": 11, "tilt": 15}
CENTER_US = 1500
# 只是常见定位舵机的脉宽范围，不代表这台云台能走到；实际限位用启动参数收窄。
HARD_MIN_US = 500
HARD_MAX_US = 2500
RELAY_GPIO = 17
FIRE_S = 0.5  # 每次通电时长。
FIRE_COOLDOWN_S = 1.0  # 两次之间的间隔，避免兜底进程与下一次重叠。
MAX_STEP_S = 0.05  # 主循环卡顿后单次最多按 50ms 积分，避免位置突跳。


class FakeDriver:
    """不接硬件时使用，只记录输出。"""
    def __init__(self):
        self.outputs = {}
        self.relay_on = False
        self.closed = False

    def relay(self, on):
        self.relay_on = on

    def write(self, channel, microseconds):
        self.outputs[channel] = microseconds

    def off(self, channel):
        self.outputs.pop(channel, None)

    def close(self):
        self.closed = True


class PCA9685Driver:
    """直接读写 /dev/i2c-1，预分频与之前的单脉冲测试脚本一致。"""
    MODE1 = 0x00
    MODE2 = 0x01
    PRE_SCALE = 0xFE
    LED0_ON_L = 0x06
    FULL_OFF = 0x10

    def __init__(self, bus="/dev/i2c-1", address=0x40):
        import fcntl

        # 同一时间只允许一个接收端控制舵机。
        self.lock_file = open("/tmp/vision-servo.lock", "w")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock_file.close()
            raise RuntimeError("另一个舵机控制程序仍在运行") from None
        self.fd = os.open(bus, os.O_RDWR)
        try:
            fcntl.ioctl(self.fd, 0x0703, address)  # I2C_SLAVE
            self._configure()
            self.relay(False)
        except Exception:
            os.close(self.fd)
            self.lock_file.close()
            raise

    def _read(self, register):
        os.write(self.fd, bytes([register]))
        return os.read(self.fd, 1)[0]

    def _write(self, *values):
        if os.write(self.fd, bytes(values)) != len(values):
            raise OSError("I2C 写入不完整")

    def _base(self, channel):
        return self.LED0_ON_L + 4 * channel

    def _configure(self):
        mode1 = self._read(self.MODE1)
        if mode1 & 0x40:
            raise RuntimeError("PCA9685 配置为外部时钟，拒绝启动")
        if self._read(self.MODE2) != 0x04:
            raise RuntimeError("PCA9685 输出模式异常，拒绝启动")
        others = [c for c in range(16) if c not in CHANNELS.values()
                  and not self._read(self._base(c) + 3) & self.FULL_OFF]
        if others:
            raise RuntimeError(f"其他通道仍在输出，拒绝修改频率：{others}")
        for channel in CHANNELS.values():
            self.off(channel)
        # 0x20 开启寄存器自增，让一次脉宽更新在同一个 I2C 事务内生效。
        awake = (mode1 & 0x6F) | 0x20
        self._write(self.MODE1, awake | 0x10)
        self._write(self.PRE_SCALE, 121)  # 50 Hz
        self._write(self.MODE1, awake)
        time.sleep(0.005)

    def write(self, channel, microseconds):
        ticks = round(microseconds * 4096 / 20_000)
        self._write(self._base(channel), 0, 0, ticks & 0xFF, ticks >> 8)

    def off(self, channel):
        self._write(self._base(channel) + 3, self.FULL_OFF)

    def relay(self, on):
        if on:
            # 先安排独立的兜底断开：本程序即使被强杀，继电器也不会一直吸合。
            subprocess.Popen(
                ["sh", "-c", f"sleep {FIRE_S + 0.5}; pinctrl set {RELAY_GPIO} op dl"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
        subprocess.run(["pinctrl", "set", str(RELAY_GPIO), "op", "dh" if on else "dl"],
                       check=True, timeout=1, stdout=subprocess.DEVNULL)

    def close(self):
        os.close(self.fd)
        self.lock_file.close()


class GimbalController:
    """按速度移动两轴；限位、限速和超时都在树莓派端执行。"""
    def __init__(self, driver, limits, speed_us_s=80.0, timeout_s=0.5):
        for axis in CHANNELS:
            low, high = limits[axis]
            if not HARD_MIN_US <= low <= CENTER_US <= high <= HARD_MAX_US:
                raise ValueError(
                    f"{axis} 限位须满足 {HARD_MIN_US} <= min <= {CENTER_US} <= max <= {HARD_MAX_US}")
        if not 10 <= speed_us_s <= 300:
            raise ValueError("speed 须在 10..300 微秒/秒")
        if not 0.2 <= timeout_s <= 1.0:
            raise ValueError("timeout 须在 0.2..1.0 秒")
        self.driver = driver
        self.limits = limits
        self.speed = speed_us_s
        self.timeout = timeout_s
        # 舵机没有位置反馈：首次启用按中位输出，之后从上次指令位置恢复。
        self.position = {axis: float(CENTER_US) for axis in CHANNELS}
        self.output = {}
        self.motion = {axis: 0 for axis in CHANNELS}
        self.armed = False
        self.reason = "not_armed"
        self.fire_until = None
        self.ready_at = 0.0
        self.last_command = 0.0
        self.last_tick = 0.0

    def disarm(self, reason):
        self.armed = False
        self.reason = reason
        self.motion = {axis: 0 for axis in CHANNELS}
        error = None
        self.fire_until = None
        try:
            self.driver.relay(False)
        except (OSError, subprocess.SubprocessError) as exc:  # 继续关闭舵机。
            error = exc
        for channel in CHANNELS.values():
            try:
                self.driver.off(channel)
            except OSError as exc:  # 一路失败也要继续尝试关闭另一路。
                error = exc
        self.output.clear()
        if error:
            raise error

    def cease(self, now):
        if self.fire_until is not None:
            self.driver.relay(False)
            self.fire_until = None
            self.ready_at = now + FIRE_COOLDOWN_S

    def _apply(self):
        for axis, channel in CHANNELS.items():
            value = round(self.position[axis])
            if self.output.get(axis) != value:
                self.driver.write(channel, value)
                self.output[axis] = value

    def handle(self, message, now):
        command = message.get("cmd") if isinstance(message, dict) else None
        if command == "arm":
            self.armed = True
            self.reason = ""
            self.motion = {axis: 0 for axis in CHANNELS}
            self.last_command = self.last_tick = now
            self._apply()
        elif command == "drive":
            values = {axis: message.get(axis) for axis in CHANNELS}
            # 手动为 -1/0/1；自动跟随发送 -1..1 的速度比例。
            if not all(type(v) in (int, float) and -1 <= v <= 1 for v in values.values()):
                self.disarm("bad_command")
            elif self.armed:
                self.motion = values
                self.last_command = now
        elif command == "fire":
            # 通电中的重复请求不会延长时间。
            if self.armed and self.fire_until is None and now >= self.ready_at:
                self.driver.relay(True)
                self.fire_until = now + FIRE_S
        elif command == "cease":
            self.cease(now)
        elif command == "off":
            self.disarm("stopped")
        else:
            self.disarm("bad_command")

    def tick(self, now):
        if not self.armed:
            return
        if now - self.last_command > self.timeout:
            self.disarm("timeout")
            return
        if self.fire_until is not None and now >= self.fire_until:
            self.cease(now)
        elapsed = max(0.0, min(MAX_STEP_S, now - self.last_tick))
        self.last_tick = now
        for axis in CHANNELS:
            low, high = self.limits[axis]
            moved = self.position[axis] + self.motion[axis] * self.speed * elapsed
            self.position[axis] = max(low, min(high, moved))
        self._apply()

    def status(self):
        return {"event": "status", "armed": self.armed, "reason": self.reason,
                "pan_us": round(self.position["pan"]),
                "tilt_us": round(self.position["tilt"]),
                "firing": self.fire_until is not None}


def run(controller, source, sink, stop):
    """主循环。读写放在独立线程，管道阻塞不影响超时关断。"""
    incoming = queue.Queue()
    outgoing = queue.Queue(maxsize=1)

    def reader():
        try:
            for line in source:
                incoming.put((time.monotonic(), line))
        except (OSError, ValueError):
            pass
        stop.set()

    def writer():
        while True:
            line = outgoing.get()
            try:
                sink.write(line + "\n")
                sink.flush()
            except (OSError, ValueError):
                stop.set()
                return

    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=writer, daemon=True).start()
    last_report = 0.0
    try:
        while not stop.is_set():
            # 先判超时，再处理积压命令，断网恢复后旧指令不会让云台继续动。
            controller.tick(time.monotonic())
            while not incoming.empty():
                received, line = incoming.get()
                try:
                    message = json.loads(line)
                except ValueError:
                    message = None
                controller.handle(message, received)
            now = time.monotonic()
            if now - last_report >= 0.1 and not outgoing.full():
                outgoing.put_nowait(json.dumps(controller.status()))
                last_report = now
            stop.wait(0.02)
    finally:
        controller.disarm("exit")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true", help="不访问硬件")
    # 默认限位是目前实机动作过的范围，扩大前先确认机械行程。
    parser.add_argument("--pan-min", type=int, default=1450)
    parser.add_argument("--pan-max", type=int, default=1550)
    parser.add_argument("--tilt-min", type=int, default=1450)
    parser.add_argument("--tilt-max", type=int, default=1550)
    parser.add_argument("--speed", type=float, default=80.0, help="微秒/秒")
    parser.add_argument("--timeout", type=float, default=0.5, help="秒")
    args = parser.parse_args(argv)

    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    driver = None
    try:
        limits = {"pan": (args.pan_min, args.pan_max), "tilt": (args.tilt_min, args.tilt_max)}
        # 参数不合法时，在打开硬件之前就退出。
        GimbalController(FakeDriver(), limits, args.speed, args.timeout)
        driver = FakeDriver() if args.fake else PCA9685Driver()
        controller = GimbalController(driver, limits, args.speed, args.timeout)
        run(controller, sys.stdin, sys.stdout, stop)
        return 0
    except Exception as exc:
        try:
            print(json.dumps({"event": "error", "message": str(exc)}), flush=True)
        except OSError:
            pass
        return 1
    finally:
        if driver:
            driver.close()


if __name__ == "__main__":
    # 读线程可能仍阻塞在 stdin 上；舵机已关闭，直接结束进程。
    code = main()
    try:
        sys.stdout.flush()
    except OSError:
        pass
    os._exit(code)
