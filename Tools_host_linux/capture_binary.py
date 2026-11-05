"""Receive the board's native binary frames over SSH; write only on this PC."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import ipaddress
import os
from pathlib import Path, PurePosixPath
import re
import select
import shlex
import subprocess
import sys
import tempfile
from host_paths import data_directory


DATA_DIRECTORY = data_directory()
FRAME_BYTES = 160 * 120
MAX_LINE = 256
READ_TIMEOUT = 10
CONFIG_NAMES = (
    "threshold", "automatic", "bottom_skip", "min_width", "max_shift",
    "lookahead", "cross_expand", "ring_expand", "stable_limit",
)


class CaptureError(ValueError):
    """The capture is incomplete or does not match the binary wire protocol."""


def _line(stream) -> tuple[str, list[str]]:
    raw = bytearray()
    for _ in range(MAX_LINE):
        value = stream.read(1)
        if len(value) != 1:
            raise CaptureError("行被截断或缺少结束标记")
        raw.extend(value)
        if value == b"\n":
            try:
                text = raw[:-1].decode("ascii")
            except UnicodeDecodeError as exc:
                raise CaptureError("协议行不是 ASCII") from exc
            return text, text.split(" ")
    raise CaptureError("协议行超过 256 字节")


def _integers(tokens: list[str]) -> list[int]:
    if any(re.fullmatch(r"-?[0-9]+", token) is None for token in tokens):
        raise CaptureError("协议字段必须是十进制整数")
    return [int(token) for token in tokens]


def _payload(stream) -> bytes:
    data = bytearray()
    while len(data) < FRAME_BYTES:
        chunk = stream.read(FRAME_BYTES - len(data))
        if not chunk:
            raise CaptureError(f"帧被截断：只有 {len(data)}/{FRAME_BYTES} 字节")
        if len(chunk) > FRAME_BYTES - len(data):
            raise CaptureError("读取器返回超过请求长度的数据")
        data.extend(chunk)
    if data.count(0) + data.count(255) != FRAME_BYTES:
        raise CaptureError("帧包含 0/255 之外的像素")
    return bytes(data)


def receive(stream, bin_out, csv_out, expected_frames: int) -> dict:
    """Validate a stream and retain only fully validated frames on failure.

    CSV starts with two # metadata lines, followed by the ordinary frame table.
    EOF and END are checked here; the caller must also check SSH's exit status.
    """
    if expected_frames < 1:
        raise CaptureError("帧数必须大于 0")
    header, fields = _line(stream)
    if len(fields) != 8 or fields[:2] != ["BINARY_CAPTURE", "1"]:
        raise CaptureError("不是 BINARY_CAPTURE 1 数据流，可能混入了日志")
    width, height, size, count, requested_fps, actual_fps = _integers(fields[2:])
    if (width, height, size, count, requested_fps) != (160, 120, FRAME_BYTES, expected_frames, 90):
        raise CaptureError("尺寸、帧字节数、帧数或请求帧率不匹配")
    if not 0 <= actual_fps <= 1_000_000:
        raise CaptureError("驱动回读帧率不合法")
    config_line, fields = _line(stream)
    if len(fields) != 10 or fields[0] != "CONFIG":
        raise CaptureError("缺少 CONFIG 元数据")
    values = _integers(fields[1:])
    limits = ((0, 255), (0, 1), (0, 119), (1, 160), (1, 160),
              (0, 119), (1, 160), (1, 160), (0, 160))
    if any(not low <= value <= high for value, (low, high) in zip(values, limits)):
        raise CaptureError("CONFIG 参数超出原生图像范围")
    csv_out.write(f"# {header}\n# {config_line}\n")
    writer = csv.writer(csv_out, lineterminator="\n")
    writer.writerow(("seq", "timestamp_ns", "threshold_used"))
    previous_timestamp = 0
    for expected_seq in range(1, expected_frames + 1):
        _, fields = _line(stream)
        if len(fields) != 4 or fields[0] != "FRAME":
            raise CaptureError(f"第 {expected_seq} 帧缺少 FRAME 行")
        sequence, timestamp, threshold = _integers(fields[1:])
        if sequence != expected_seq or timestamp <= previous_timestamp or not 0 <= threshold <= 255:
            raise CaptureError(f"第 {expected_seq} 帧序号、时间戳或阈值不合法")
        data = _payload(stream)
        # Protocol and pixels are complete before either output receives this frame.
        bin_position, csv_position = bin_out.tell(), csv_out.tell()
        try:
            if bin_out.write(data) != FRAME_BYTES:
                raise OSError("帧写入不完整")
            writer.writerow((sequence, timestamp, threshold))
            bin_out.flush()
            csv_out.flush()
        except BaseException:
            bin_out.seek(bin_position)
            bin_out.truncate()
            csv_out.seek(csv_position)
            csv_out.truncate()
            raise
        previous_timestamp = timestamp
    _, fields = _line(stream)
    if fields != ["END", str(expected_frames)]:
        raise CaptureError("END 帧数不匹配或结束标记缺失")
    if stream.read(1) != b"":
        raise CaptureError("END 后仍有额外数据")
    return {
        "width": width, "height": height, "frame_bytes": size, "frames": count,
        "requested_fps": requested_fps, "actual_fps_x1000": actual_fps,
        "config": dict(zip(CONFIG_NAMES, values)),
    }


class PipeReader:
    """An inactivity timeout around an unbuffered pipe, with at most 64 KiB held."""

    def __init__(self, stream, timeout: float = READ_TIMEOUT, initial_timeout: float | None = None):
        self.fd = stream.fileno()
        self.timeout = timeout
        self.initial_timeout = initial_timeout
        self.buffer = bytearray()

    def read(self, size: int) -> bytes:
        if size <= 0:
            return b""
        if not self.buffer:
            timeout = self.timeout if self.initial_timeout is None else self.initial_timeout
            if not select.select([self.fd], [], [], timeout)[0]:
                raise TimeoutError(f"SSH 数据超过 {timeout:g} 秒未到达")
            self.buffer.extend(os.read(self.fd, 65536))
            self.initial_timeout = None
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result


def host_name(value: str) -> str:
    if "%" in value:
        raise argparse.ArgumentTypeError("请输入不带 scope 的 IP 或主机名")
    try:
        ipaddress.ip_address(value)
        return value
    except ValueError:
        labels = value.rstrip(".").split(".")
        if (not value or len(value) > 253 or re.fullmatch(r"[0-9.]+", value) or
                any(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", part)
                    is None for part in labels)):
            raise argparse.ArgumentTypeError("请输入有效 IP 或主机名，不要包含用户、端口或 shell 字符")
        return value


def main_path(value: str) -> str:
    if not PurePosixPath(value).is_absolute() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise argparse.ArgumentTypeError("--main 必须是板端 main 的绝对路径")
    return value


def frame_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--frames 必须为正整数") from exc
    if not 1 <= count <= 4_294_967_295:
        raise argparse.ArgumentTypeError("--frames 必须在 1..4294967295 范围内")
    return count


def ssh_command(host: str, executable: str, frames: int) -> list[str]:
    return [
        "ssh", "-T", "-o", "ConnectTimeout=10",
        "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
        "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
        f"root@{host}", f"exec {shlex.quote(executable)} --binary-export {frames}",
    ]


def _stop(process) -> None:
    if process.stdout is not None:
        process.stdout.close()
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=host_name)
    parser.add_argument("--frames", type=frame_count, default=2700)
    parser.add_argument("--main", type=main_path, default="/root/main", dest="executable")
    args = parser.parse_args(argv)
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(
        prefix=f"binary-capture-{datetime.now():%Y%m%d-%H%M%S}-", dir=DATA_DIRECTORY))
    process = None
    try:
        process = subprocess.Popen(
            ssh_command(args.host, args.executable, args.frames), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=None, bufsize=0,
        )
        with (directory / "frames.bin").open("wb") as binary, (directory / "frames.csv").open(
                "w", encoding="utf-8", newline="") as metadata:
            receive(PipeReader(process.stdout, initial_timeout=60), binary, metadata, args.frames)
        if process.wait(timeout=READ_TIMEOUT) != 0:
            raise CaptureError("SSH 退出码非零，采集未完成")
    except KeyboardInterrupt:
        print(f"采集已中断，未完成；完整帧前缀保留在：{directory}", file=sys.stderr)
        return 130
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"采集未完成：{exc}；完整帧前缀保留在：{directory}", file=sys.stderr)
        return 1
    finally:
        if process is not None:
            _stop(process)
    print(f"采集完成：{args.frames} 帧；保存到：{directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
