"""Linux V4L2 camera controls used by the local USB-camera settings dialog."""

from __future__ import annotations

import errno
try:
    import fcntl
except ImportError:  # Windows has no Linux V4L2 ioctl interface.
    fcntl = None
import os
import struct
from dataclasses import dataclass


def _iowr(number: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord("V") << 8) | number


_QUERY = struct.Struct("<II32siiiiIII")
_VALUE = struct.Struct("<Ii")
_MENU = struct.Struct("<II32sI")
VIDIOC_QUERYCTRL = _iowr(36, _QUERY.size)
VIDIOC_QUERYMENU = _iowr(37, _MENU.size)
VIDIOC_G_CTRL = _iowr(27, _VALUE.size)
VIDIOC_S_CTRL = _iowr(28, _VALUE.size)

TYPE_INTEGER = 1
TYPE_BOOLEAN = 2
TYPE_MENU = 3
FLAG_DISABLED = 0x0001
FLAG_GRABBED = 0x0002
FLAG_READ_ONLY = 0x0004
FLAG_INACTIVE = 0x0010

EXPOSURE_MODE = 0x009A0901
EXPOSURE_TIME = 0x009A0902
BRIGHTNESS = 0x00980900
CONTRAST = 0x00980901
SATURATION = 0x00980902
HUE = 0x00980903
AUTO_WHITE_BALANCE = 0x0098090C
GAMMA = 0x00980910
AUTO_GAIN = 0x00980912
GAIN = 0x00980913
POWER_LINE = 0x00980918
WHITE_BALANCE_TEMPERATURE = 0x0098091A
SHARPNESS = 0x0098091B
BACKLIGHT_COMPENSATION = 0x0098091C
FOCUS_AUTO = 0x009A090C
FOCUS_ABSOLUTE = 0x009A090A

CONTROL_LABELS = (
    (EXPOSURE_MODE, "曝光模式"),
    (EXPOSURE_TIME, "曝光值"),
    (AUTO_GAIN, "自动增益"),
    (GAIN, "增益"),
    (BRIGHTNESS, "亮度"),
    (AUTO_WHITE_BALANCE, "自动白平衡"),
    (WHITE_BALANCE_TEMPERATURE, "白平衡色温"),
    (POWER_LINE, "抗闪烁频率"),
    (CONTRAST, "对比度"),
    (SATURATION, "饱和度"),
    (HUE, "色调"),
    (GAMMA, "Gamma"),
    (SHARPNESS, "锐度"),
    (BACKLIGHT_COMPENSATION, "背光补偿"),
    (FOCUS_AUTO, "自动对焦"),
    (FOCUS_ABSOLUTE, "对焦位置"),
)

MENU_TRANSLATIONS = {
    EXPOSURE_MODE: {0: "自动", 1: "手动", 2: "快门优先", 3: "自动（光圈优先）"},
    POWER_LINE: {0: "关闭", 1: "50 Hz", 2: "60 Hz", 3: "自动"},
}


@dataclass(frozen=True)
class ControlInfo:
    id: int
    label: str
    kind: int
    minimum: int
    maximum: int
    step: int
    default: int
    flags: int
    value: int | None
    menu: tuple[tuple[int, str], ...] = ()

    @property
    def writable(self) -> bool:
        return not self.flags & (FLAG_DISABLED | FLAG_GRABBED | FLAG_READ_ONLY | FLAG_INACTIVE)


class CameraControls:
    def __init__(self, device_path: str) -> None:
        if fcntl is None:
            raise OSError("Windows 不支持 Linux V4L2 设置；板端摄像头帧率仍可在右侧调整。")
        if not device_path.startswith(("/dev/video", "/dev/v4l/")):
            raise ValueError("只能调节本机 Linux 摄像头设备")
        self.device_path = device_path
        self.fd = os.open(device_path, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> CameraControls:
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _ioctl(self, request: int, data: bytearray) -> None:
        if self.fd < 0:
            raise OSError("摄像头设备已关闭")
        fcntl.ioctl(self.fd, request, data, True)

    def query(self, control_id: int, label: str) -> ControlInfo | None:
        data = bytearray(_QUERY.pack(control_id, 0, b"", 0, 0, 0, 0, 0, 0, 0))
        try:
            self._ioctl(VIDIOC_QUERYCTRL, data)
        except OSError as exc:
            if exc.errno in (errno.EINVAL, errno.ENOTTY):
                return None
            raise
        (_, kind, _, minimum, maximum, step, default, flags, _, _) = _QUERY.unpack(data)
        if flags & FLAG_DISABLED or kind not in (TYPE_INTEGER, TYPE_BOOLEAN, TYPE_MENU):
            return None
        try:
            value = self.get(control_id)
        except OSError:
            value = None
        menu: list[tuple[int, str]] = []
        if kind == TYPE_MENU:
            for index in range(minimum, maximum + 1):
                item = bytearray(_MENU.pack(control_id, index, b"", 0))
                try:
                    self._ioctl(VIDIOC_QUERYMENU, item)
                except OSError as exc:
                    if exc.errno == errno.EINVAL:
                        continue
                    raise
                _, _, raw_name, _ = _MENU.unpack(item)
                name = raw_name.split(b"\0", 1)[0].decode("utf-8", "replace")
                name = MENU_TRANSLATIONS.get(control_id, {}).get(index, name)
                menu.append((index, name))
        return ControlInfo(
            control_id, label, kind, minimum, maximum, max(1, step),
            default, flags, value, tuple(menu),
        )

    def list_controls(self) -> list[ControlInfo]:
        return [info for control_id, label in CONTROL_LABELS
                if (info := self.query(control_id, label)) is not None]

    def get(self, control_id: int) -> int:
        data = bytearray(_VALUE.pack(control_id, 0))
        self._ioctl(VIDIOC_G_CTRL, data)
        return _VALUE.unpack(data)[1]

    def set(self, control_id: int, value: int) -> int:
        data = bytearray(_VALUE.pack(control_id, value))
        self._ioctl(VIDIOC_S_CTRL, data)
        return self.get(control_id)
