"""Background reader for RTSP, network video and Linux camera devices."""

from __future__ import annotations

import threading
import sys
from urllib.parse import urlparse

import cv2
import numpy as np


RETRY_DELAY = 1.5


def parse_live_source(text: str) -> tuple[str, str | int]:
    """Select the receiver from a user-entered URL or camera device."""
    value = text.strip()
    if value.isdecimal():
        return "capture", int(value)
    if (value.startswith("/dev/video") and value[10:].isdecimal()) or value.startswith("/dev/v4l/by-id/"):
        return "capture", value
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        if parsed.path.lower().endswith((".m3u8", ".mp4", ".mkv", ".avi", ".mov")):
            return "capture", value
        return "mjpeg", value
    if parsed.scheme in {"rtsp", "rtmp", "udp", "tcp"} and parsed.netloc:
        return "capture", value
    raise ValueError("请输入 MJPEG/RTSP 地址、/dev/video0 或摄像头编号 0")


class CaptureStream:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: np.ndarray | None = None
        self._status = "未连接"
        self._sequence = 0

    def start(self, source: str | int) -> None:
        self.stop()
        self._stop = threading.Event()
        with self._lock:
            self._latest = None
            self._sequence = 0
            self._status = "正在连接…"
        self._thread = threading.Thread(
            target=self._run, args=(source, self._stop), daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.3)
        self._thread = None
        with self._lock:
            self._latest = None
            self._status = "未连接"

    def latest(self, after_sequence: int) -> tuple[int, np.ndarray | None, str]:
        with self._lock:
            frame = self._latest if self._sequence != after_sequence else None
            return self._sequence, frame, self._status

    def _run(self, source: str | int, stop: threading.Event) -> None:
        while not stop.is_set():
            capture = None
            try:
                if isinstance(source, int) or source.startswith(("/dev/video", "/dev/v4l/")):
                    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2)
                else:
                    capture = cv2.VideoCapture(
                        source, cv2.CAP_FFMPEG,
                        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000],
                    )
                if not capture.isOpened():
                    raise OSError("无法打开图像源，请检查地址、设备权限和协议")
                with self._lock:
                    if not stop.is_set():
                        self._status = "已连接，等待画面"
                while not stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        raise ConnectionError("图像源已断开或播放结束")
                    with self._lock:
                        if stop.is_set():
                            break
                        self._latest = frame.copy()
                        self._sequence += 1
                        self._status = "正在接收图像"
            except (OSError, ValueError, cv2.error) as exc:
                if not stop.is_set():
                    with self._lock:
                        self._status = f"图像源中断：{exc}；正在重连"
            finally:
                if capture is not None:
                    capture.release()
            if stop.wait(RETRY_DELAY):
                break
