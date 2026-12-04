"""Xbox 兼容手柄（XInput）读取。只用标准库 ctypes，仅 Windows 可用。"""
import ctypes
from dataclasses import dataclass
import math
import sys
import time

BUTTONS = {
    "up": 0x0001, "down": 0x0002, "left": 0x0004, "right": 0x0008,
    "start": 0x0010, "back": 0x0020, "lb": 0x0100, "rb": 0x0200,
    "a": 0x1000, "b": 0x2000, "x": 0x4000, "y": 0x8000,
}
STICK_DEADZONE = 0.24  # 约等于 XInput 推荐的左摇杆死区 7849/32767。
RESCAN_S = 1.0  # 未连接时每秒最多查找一次，空槽位查询比较慢。


@dataclass(frozen=True)
class PadState:
    buttons: frozenset
    stick: tuple  # (x, y)，右正、上正，已去死区，范围 -1..1


NEUTRAL = PadState(frozenset(), (0.0, 0.0))


def shape_stick(x, y, deadzone=STICK_DEADZONE):
    """径向死区后重新缩放，再取平方：小幅推杆可以微调，推到底为全速。"""
    magnitude = math.hypot(x, y)
    if magnitude <= deadzone:
        return 0.0, 0.0
    scaled = min(1.0, (magnitude - deadzone) / (1 - deadzone))
    factor = scaled * scaled / magnitude
    return (max(-1.0, min(1.0, x * factor)), max(-1.0, min(1.0, y * factor)))


def decode(buttons, thumb_x, thumb_y):
    """把 XInput 原始数据换成按键集合和摇杆比例。"""
    pressed = frozenset(name for name, bit in BUTTONS.items() if buttons & bit)
    return PadState(pressed, shape_stick(thumb_x / 32767, thumb_y / 32767))


class _Gamepad(ctypes.Structure):
    _fields_ = [("wButtons", ctypes.c_ushort), ("bLeftTrigger", ctypes.c_ubyte),
                ("bRightTrigger", ctypes.c_ubyte), ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short), ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]


class _State(ctypes.Structure):
    _fields_ = [("dwPacketNumber", ctypes.c_ulong), ("Gamepad", _Gamepad)]


class XInputPad:
    """poll() 返回 PadState；没有手柄或读取失败时返回 None。"""
    def __init__(self):
        self.dll = None
        self.index = None
        self.next_scan = 0.0
        if sys.platform == "win32":
            for name in ("xinput1_4", "xinput1_3", "xinput9_1_0"):
                try:
                    self.dll = ctypes.WinDLL(name)
                    break
                except OSError:
                    continue

    def poll(self):
        if self.dll is None:
            return None
        if self.index is None:
            now = time.monotonic()
            if now < self.next_scan:
                return None
            self.next_scan = now + RESCAN_S
            slots = range(4)
        else:
            slots = (self.index,)
        state = _State()
        for slot in slots:
            if self.dll.XInputGetState(slot, ctypes.byref(state)) == 0:
                self.index = slot
                pad = state.Gamepad
                return decode(pad.wButtons, pad.sThumbLX, pad.sThumbLY)
        self.index = None  # 断开后按未连接处理，摇杆值归零。
        return None
