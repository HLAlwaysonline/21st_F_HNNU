"""Small HTTP MJPEG receiver for any compatible image source."""

import http.client
import socket
import threading
import urllib.error
import urllib.request
from urllib.parse import urlparse


MAX_BUFFER = 16 * 1024 * 1024
RETRY_DELAY = 1.5


class MjpegStream:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: bytes | None = None
        self._status = "未连接"
        self._sequence = 0
        self._socket: socket.socket | None = None

    def start(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("请输入 HTTP MJPEG 图像流地址")
        self.stop()
        self._stop = threading.Event()
        with self._lock:
            self._latest = None
            self._sequence = 0
            self._status = "正在连接…"
        self._thread = threading.Thread(target=self._run, args=(url, self._stop), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            active_socket, self._socket = self._socket, None
        if active_socket is not None:
            try:
                # Interrupt read1/getresponse without waiting for a buffered-file lock.
                active_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=0.1)
        self._thread = None
        with self._lock:
            self._latest = None
            self._status = "未连接"

    def latest(self, after_sequence: int) -> tuple[int, bytes | None, str]:
        with self._lock:
            data = self._latest if self._sequence != after_sequence else None
            return self._sequence, data, self._status

    def _run(self, url: str, stop: threading.Event) -> None:
        def remember(active_socket):
            with self._lock:
                if stop.is_set():
                    active_socket.close()
                    raise ConnectionAbortedError("图传已停止")
                self._socket = active_socket

        class HTTPConnection(http.client.HTTPConnection):
            def connect(connection):
                super().connect()
                remember(connection.sock)

        class HTTPSConnection(http.client.HTTPSConnection):
            def connect(connection):
                super().connect()
                remember(connection.sock)

        class HTTPHandler(urllib.request.HTTPHandler):
            def http_open(handler, request):
                return handler.do_open(HTTPConnection, request)

        class HTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(handler, request):
                return handler.do_open(HTTPSConnection, request, context=handler._context)

        # Retain urllib's redirect/proxy handling while tracking the actual socket.
        opener = urllib.request.build_opener(HTTPHandler(), HTTPSHandler())
        request = urllib.request.Request(url, headers={"User-Agent": "LinuxVisionHost/1.0"})
        while not stop.is_set():
            try:
                with opener.open(request, timeout=4) as response:
                    if stop.is_set():
                        return
                    content_type = response.headers.get("Content-Type", "")
                    if "multipart/" not in content_type.lower():
                        raise ValueError("地址没有返回 MJPEG 图像流，请检查图像源地址")
                    with self._lock:
                        if stop.is_set():
                            return
                        self._status = "已连接，等待画面"
                    buffer = bytearray()
                    while not stop.is_set():
                        chunk = response.read1(8192)
                        if not chunk:
                            raise ConnectionError("图像流已断开")
                        if stop.is_set():
                            break
                        buffer.extend(chunk)
                        while True:
                            start = buffer.find(b"\xff\xd8")
                            if start < 0:
                                if len(buffer) > MAX_BUFFER:
                                    del buffer[:-2]
                                break
                            end = buffer.find(b"\xff\xd9", start + 2)
                            if end < 0:
                                if start:
                                    del buffer[:start]
                                if len(buffer) > MAX_BUFFER:
                                    buffer.clear()
                                break
                            jpeg = bytes(buffer[start:end + 2])
                            del buffer[:end + 2]
                            with self._lock:
                                if stop.is_set():
                                    break
                                self._latest = jpeg
                                self._sequence += 1
                                self._status = "正在接收图像"
            except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException) as exc:
                if not stop.is_set():
                    with self._lock:
                        if not stop.is_set():
                            self._status = f"图像流中断：{exc}；正在重连"
            finally:
                with self._lock:
                    if self._stop is stop:
                        self._socket = None
            if stop.wait(RETRY_DELAY):
                break
