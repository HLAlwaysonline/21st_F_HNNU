"""Read the board's exact pre-overlay 160x120 binary pixels; no local thresholding."""

import numpy as np
from PySide6.QtCore import QObject, QTimer, QUrl
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

PGM_HEADER = b"P5\n160 120\n255\n"
MAX_BYTES = len(PGM_HEADER) + 160 * 120


class BinarySnapshotStream(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = QNetworkAccessManager(self)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._request)
        self._reply = None
        self._latest = None
        self._sequence = 0
        self._status = "未连接"
        self._buffer = bytearray()
        self._error = ""
        self._url = QUrl()

    def start(self, url: str) -> None:
        self.stop()
        self._url = QUrl(url)
        self._sequence = 0
        self._status = "正在获取板端原始二值图…"
        self.timer.start()
        self._request()

    def stop(self) -> None:
        self.timer.stop()
        reply, self._reply = self._reply, None
        if reply is not None:
            reply.abort()
        self._latest = None
        self._status = "未连接"

    def latest(self, after_sequence: int):
        return self._sequence, self._latest if self._sequence != after_sequence else None, self._status

    def _request(self) -> None:
        if self._reply is not None:
            return  # 一个请求完成后才取下一帧，延迟时不积压。
        request = QNetworkRequest(self._url)
        request.setTransferTimeout(1200)
        self._buffer = bytearray()
        self._error = ""
        reply = self.manager.get(request)
        self._reply = reply
        reply.setReadBufferSize(MAX_BYTES + 1)
        reply.readyRead.connect(lambda: self._read(reply))
        reply.finished.connect(lambda: self._finished(reply))

    def _read(self, reply) -> None:
        if reply is not self._reply or self._error:
            return
        self._buffer.extend(bytes(reply.readAll()))
        if len(self._buffer) > MAX_BYTES:
            self._error = "板端二值图长度异常"
            reply.abort()

    def _finished(self, reply) -> None:
        if reply is not self._reply:
            reply.deleteLater()
            return
        self._read(reply)
        self._reply = None
        try:
            if self._error:
                raise ValueError(self._error)
            if reply.error() != QNetworkReply.NoError:
                raise ValueError("二值接口未就绪或请求失败：" + reply.errorString())
            mime = bytes(reply.rawHeader("Content-Type")).split(b";", 1)[0].strip()
            if mime != b"image/x-portable-graymap":
                raise ValueError("板端未提供原始二值接口，请更新板端程序")
            data = bytes(self._buffer)
            if len(data) != MAX_BYTES or not data.startswith(PGM_HEADER):
                raise ValueError("板端二值图尺寸/格式不匹配，需要160×120原始像素")
            frame = np.frombuffer(data, np.uint8, offset=len(PGM_HEADER)).reshape(120, 160)
            if np.any((frame != 0) & (frame != 255)):
                raise ValueError("收到的并非纯二值像素；拒绝本机重新二值化")
            self._latest = frame.copy()
            self._sequence += 1
            self._status = "正在接收板端原始二值图（无损、无扫线/文字）"
        except ValueError as exc:
            self._latest = None
            self._status = str(exc)
        finally:
            reply.deleteLater()
