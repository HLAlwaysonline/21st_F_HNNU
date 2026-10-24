"""Protocol and CLI checks only; no board, motor or network is contacted."""

import argparse
import contextlib
import csv
import io
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import capture_binary as capture


CONFIG = b"CONFIG 125 1 27 6 18 37 15 13 4\n"
PAYLOAD = b"\x00\xff" * (capture.FRAME_BYTES // 2)


def wire(frames=2):
    header = f"BINARY_CAPTURE 1 160 120 19200 {frames} 90 90000\n".encode()
    data = header + CONFIG
    for seq in range(1, frames + 1):
        data += f"FRAME {seq} {seq * 1000000} {120 + seq}\n".encode() + PAYLOAD
    return data + f"END {frames}\n".encode()


def csv_frames(output):
    return list(csv.DictReader(line for line in output.getvalue().splitlines() if not line.startswith("#")))


class ShortReader(io.BytesIO):
    def read(self, size=-1):
        return super().read(min(size, 7) if size >= 0 else 7)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.binary = io.BytesIO()
        self.metadata = io.StringIO()

    def receive(self, data, expected=2, reader=io.BytesIO):
        return capture.receive(reader(data), self.binary, self.metadata, expected)

    def test_valid_stream_and_metadata(self):
        result = self.receive(wire())
        self.assertEqual(self.binary.getvalue(), PAYLOAD * 2)
        self.assertEqual(result["actual_fps_x1000"], 90000)
        self.assertEqual(result["config"]["lookahead"], 37)
        self.assertTrue(self.metadata.getvalue().startswith("# BINARY_CAPTURE 1 160 120 19200 2 90 90000\n# CONFIG"))
        self.assertEqual(csv_frames(self.metadata), [
            {"seq": "1", "timestamp_ns": "1000000", "threshold_used": "121"},
            {"seq": "2", "timestamp_ns": "2000000", "threshold_used": "122"},
        ])

    def test_short_reads_are_accumulated(self):
        self.receive(wire(), reader=ShortReader)
        self.assertEqual(self.binary.getvalue(), PAYLOAD * 2)

    def test_short_second_frame_keeps_only_complete_prefix(self):
        data = wire().split(b"FRAME 2 ")[0] + b"FRAME 2 2000000 122\n" + PAYLOAD[:37]
        with self.assertRaises(capture.CaptureError):
            self.receive(data)
        self.assertEqual(self.binary.getvalue(), PAYLOAD)
        self.assertEqual(len(csv_frames(self.metadata)), 1)

    def test_missing_or_wrong_tail_is_incomplete(self):
        for tail in (b"", b"END 1\n", b"END 2", b"LOG done\n"):
            with self.subTest(tail=tail):
                self.setUp()
                with self.assertRaises(capture.CaptureError):
                    self.receive(wire()[:-6] + tail)
                self.assertEqual(self.binary.getvalue(), PAYLOAD * 2)

    def test_log_pollution_and_extra_data_are_rejected(self):
        for data in (b"camera ready\n" + wire(), wire().replace(CONFIG, CONFIG + b"ready\n"),
                     wire() + b"\n", wire() + b"camera closed\n"):
            with self.subTest(prefix=data[:30]):
                self.setUp()
                with self.assertRaises(capture.CaptureError):
                    self.receive(data)

    def test_nonbinary_frame_does_not_enter_outputs(self):
        data = wire().replace(b"FRAME 2 2000000 122\n" + PAYLOAD,
                              b"FRAME 2 2000000 122\n" + b"\x7f" + PAYLOAD[1:])
        with self.assertRaises(capture.CaptureError):
            self.receive(data)
        self.assertEqual(self.binary.getvalue(), PAYLOAD)
        self.assertEqual(len(csv_frames(self.metadata)), 1)

    def test_sequence_timestamp_and_threshold_are_checked(self):
        for invalid in (b"FRAME 1 2000000 122\n", b"FRAME 3 2000000 122\n",
                        b"FRAME 2 1000000 122\n", b"FRAME 2 999999 122\n",
                        b"FRAME 2 -1 122\n", b"FRAME 2 2000000 256\n",
                        b"FRAME 2 2000000 -1\n", b"FRAME 2 nope 122\n"):
            with self.subTest(line=invalid):
                self.setUp()
                with self.assertRaises(capture.CaptureError):
                    self.receive(wire().replace(b"FRAME 2 2000000 122\n", invalid))
                self.assertEqual(self.binary.getvalue(), PAYLOAD)
        self.setUp()
        with self.assertRaises(capture.CaptureError):
            self.receive(wire().replace(b"FRAME 1 1000000 121\n", b"FRAME 1 0 121\n"))
        self.assertEqual(self.binary.getvalue(), b"")

    def test_dimensions_version_count_and_fps_are_checked(self):
        original = wire().split(b"\n", 1)[0]
        for replacement in (
                b"BINARY_CAPTURE 2 160 120 19200 2 90 90000",
                b"BINARY_CAPTURE 1 320 120 19200 2 90 90000",
                b"BINARY_CAPTURE 1 160 240 19200 2 90 90000",
                b"BINARY_CAPTURE 1 160 120 19201 2 90 90000",
                b"BINARY_CAPTURE 1 160 120 19200 3 90 90000",
                b"BINARY_CAPTURE 1 160 120 19200 2 30 90000",
                b"BINARY_CAPTURE 1 160 120 19200 2 90 -1",
                b"BINARY_CAPTURE 1 160 120 19200 2 90 1000001"):
            with self.subTest(header=replacement):
                self.setUp()
                with self.assertRaises(capture.CaptureError):
                    self.receive(wire().replace(original, replacement, 1))
                self.assertEqual(self.binary.getvalue(), b"")

    def test_unknown_actual_fps_and_unset_lookahead_are_preserved(self):
        result = self.receive(wire().replace(b"90 90000\n", b"90 0\n").replace(
            b"27 6 18 37 15", b"27 6 18 0 15"))
        self.assertEqual(result["actual_fps_x1000"], 0)
        self.assertEqual(result["config"]["lookahead"], 0)

    def test_lines_config_and_empty_count_are_strict(self):
        for data in (b"x" * 257 + b"\n", b"\xff\n", wire().replace(CONFIG, b"CONFIG 1\n"),
                     wire().replace(CONFIG, CONFIG.replace(b"125 1", b"256 1")),
                     wire().replace(CONFIG, CONFIG.replace(b"125 1", b"125 2")),
                     wire().replace(CONFIG, CONFIG.replace(b"18 37", b"18 -1")),
                     wire().replace(b"FRAME 1 ", b"FRAME\t1 "),
                     wire().replace(CONFIG, CONFIG[:-1] + b"\r\n")):
            with self.subTest(prefix=data[:35]):
                self.setUp()
                with self.assertRaises(capture.CaptureError):
                    self.receive(data)
        with self.assertRaises(capture.CaptureError):
            self.receive(wire(), expected=0)

    def test_interruption_during_output_rolls_back_that_frame(self):
        class InterruptedOutput(io.BytesIO):
            def write(self, data):
                if self.tell():
                    super().write(data[:31])
                    raise KeyboardInterrupt
                return super().write(data)

        self.binary = InterruptedOutput()
        with self.assertRaises(KeyboardInterrupt):
            self.receive(wire())
        self.assertEqual(self.binary.getvalue(), PAYLOAD)
        self.assertEqual(len(csv_frames(self.metadata)), 1)

    def test_flush_failure_rolls_back_frame_in_memory_sinks(self):
        class FailingBinary(io.BytesIO):
            def flush(self):
                if self.tell() == 2 * capture.FRAME_BYTES:
                    raise OSError("simulated binary flush failure")
                return super().flush()

        class FailingCsv(io.StringIO):
            def flush(self):
                if self.getvalue().endswith("2,2000000,122\n"):
                    raise OSError("simulated CSV flush failure")
                return super().flush()

        for binary, metadata in ((FailingBinary(), io.StringIO()), (io.BytesIO(), FailingCsv())):
            with self.subTest(sink=type(binary).__name__ + type(metadata).__name__):
                with self.assertRaises(OSError):
                    capture.receive(io.BytesIO(wire()), binary, metadata, 2)
                self.assertEqual(binary.getvalue(), PAYLOAD)
                self.assertEqual(len(csv_frames(metadata)), 1)

    def test_file_sink_partial_write_and_flush_failures_keep_complete_prefix(self):
        class FailingSink:
            def __init__(self, wrapped, failure):
                self.wrapped, self.failure = wrapped, failure
                self.flushes = 0

            def __getattr__(self, name):
                return getattr(self.wrapped, name)

            def write(self, data):
                if self.failure == "write" and self.wrapped.tell() == capture.FRAME_BYTES:
                    self.wrapped.write(data[:31])
                    raise OSError("simulated file write failure")
                return self.wrapped.write(data)

            def flush(self):
                self.flushes += 1
                self.wrapped.flush()
                if self.failure == "flush" and self.flushes == 2:
                    raise OSError("simulated file flush failure")

        with tempfile.TemporaryDirectory(prefix="capture-binary-tests-", dir=capture.DATA_DIRECTORY) as directory:
            for failure, target in (("write", "binary"), ("flush", "binary"), ("flush", "csv")):
                with self.subTest(failure=failure, target=target):
                    binary_path, csv_path = Path(directory) / "frames.bin", Path(directory) / "frames.csv"
                    with binary_path.open("wb") as binary, csv_path.open("w", newline="") as metadata:
                        sink = FailingSink(binary if target == "binary" else metadata, failure)
                        with self.assertRaises(OSError):
                            capture.receive(io.BytesIO(wire()), sink if target == "binary" else binary,
                                            sink if target == "csv" else metadata, 2)
                    self.assertEqual(binary_path.read_bytes(), PAYLOAD)
                    rows = csv.DictReader(line for line in csv_path.read_text().splitlines()
                                          if not line.startswith("#"))
                    self.assertEqual(len(list(rows)), 1)

    def test_failed_rollback_is_propagated(self):
        class BrokenSink(io.BytesIO):
            def write(self, data):
                super().write(data[:31])
                raise OSError("write failed")

            def seek(self, position):
                raise OSError("rollback failed")

        with self.assertRaisesRegex(OSError, "rollback failed"):
            capture.receive(io.BytesIO(wire()), BrokenSink(), self.metadata, 2)


class CommandTests(unittest.TestCase):
    def test_host_and_main_validation(self):
        for host in ("192.168.3.104", "board.local", "localhost", "2001:db8::1"):
            self.assertEqual(capture.host_name(host), host)
        for host in ("-oProxyCommand=bad", "root@board", "board;id", "board name", "", "999.1.1.1",
                     "bad..name", "fe80::1%bad;id", "a" * 64 + ".local"):
            with self.subTest(host=host), self.assertRaises(argparse.ArgumentTypeError):
                capture.host_name(host)
        for path in ("main", "/root/main\nexit", "/root/main\x00"):
            with self.assertRaises(argparse.ArgumentTypeError):
                capture.main_path(path)
        path = "/root/car's bin/main; echo bad"
        command = capture.ssh_command("board.local", capture.main_path(path), 2700)
        self.assertEqual(shlex.split(command[-1]), ["exec", path, "--binary-export", "2700"])
        self.assertIn("-T", command)
        self.assertIn("ConnectTimeout=10", command)
        self.assertIn("StrictHostKeyChecking=yes", command)
        self.assertIn("UpdateHostKeys=no", command)
        self.assertIn("ServerAliveInterval=5", command)
        self.assertEqual(command[-2], "root@board.local")
        self.assertNotIn("BatchMode=yes", command)
        self.assertFalse(any("UserKnownHostsFile" in argument
                             for argument in command))

    def test_frame_count_matches_unsigned_board_limit(self):
        for value in ("1", "2700", "4294967295"):
            self.assertEqual(capture.frame_count(value), int(value))
        for value in ("0", "-1", "4294967296", "not a number"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                capture.frame_count(value)

    def test_pipe_timeout_and_buffered_eof(self):
        read_fd, write_fd = os.pipe()
        try:
            with os.fdopen(read_fd, "rb", buffering=0) as stream:
                reader = capture.PipeReader(stream, timeout=0.01)
                with self.assertRaises(TimeoutError):
                    reader.read(1)
                os.write(write_fd, b"abc")
                os.close(write_fd)
                write_fd = None
                self.assertEqual(reader.read(2), b"ab")
                self.assertEqual(reader.read(2), b"c")
                self.assertEqual(reader.read(1), b"")
                self.assertLessEqual(len(reader.buffer), 65536)
        finally:
            if write_fd is not None:
                os.close(write_fd)

    def test_initial_authentication_wait_does_not_change_later_timeout(self):
        stream = unittest.mock.Mock()
        stream.fileno.return_value = 42
        reader = capture.PipeReader(stream, initial_timeout=60)
        with patch.object(capture.select, "select", return_value=([42], [], [])) as select_call, \
                patch.object(capture.os, "read", side_effect=(b"a", b"b")):
            self.assertEqual(reader.read(1), b"a")
            self.assertEqual(reader.read(1), b"b")
        self.assertEqual([call.args[-1] for call in select_call.call_args_list], [60, 10])

    def test_main_requires_eof_and_zero_ssh_exit_and_never_overwrites(self):
        class FakeProcess:
            def __init__(self, data, code):
                self.stdout = io.BytesIO(data)
                self.returncode = code

            def wait(self, timeout):
                return self.returncode

            def poll(self):
                return self.returncode

        with tempfile.TemporaryDirectory(prefix="capture-binary-tests-", dir=capture.DATA_DIRECTORY) as directory:
            base = Path(directory)
            for code, expected in ((0, 0), (7, 1)):
                output, errors = io.StringIO(), io.StringIO()
                with patch.object(capture, "DATA_DIRECTORY", base), patch.object(
                        capture, "PipeReader", lambda stream, **kwargs: stream), patch.object(
                        capture.subprocess, "Popen", return_value=FakeProcess(wire(), code)) as popen, \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    self.assertEqual(capture.main(["192.168.3.104", "--frames", "2"]), expected)
                self.assertIsNone(popen.call_args.kwargs["stderr"])
                self.assertEqual(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
                self.assertEqual("采集完成" in output.getvalue(), code == 0)
                self.assertEqual("未完成" in errors.getvalue(), code != 0)
            captures = list(base.iterdir())
            self.assertEqual(len(captures), 2)
            for path in captures:
                self.assertEqual((path / "frames.bin").read_bytes(), PAYLOAD * 2)

    def test_main_reports_sink_failure_without_success(self):
        process = unittest.mock.Mock()
        process.stdout = io.BytesIO(wire())
        process.poll.return_value = 0
        output, errors = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory(prefix="capture-binary-tests-", dir=capture.DATA_DIRECTORY) as directory:
            with patch.object(capture, "DATA_DIRECTORY", Path(directory)), patch.object(
                    capture, "PipeReader", side_effect=lambda stream, **kwargs: stream) as reader, patch.object(
                    capture.subprocess, "Popen", return_value=process), patch.object(
                    capture, "receive", side_effect=OSError("disk rollback failed")), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                self.assertEqual(capture.main(["board.local", "--frames", "2"]), 1)
            self.assertEqual(reader.call_args.kwargs, {"initial_timeout": 60})
        self.assertNotIn("采集完成", output.getvalue())
        self.assertIn("未完成", errors.getvalue())
        self.assertIn("disk rollback failed", errors.getvalue())

    def test_main_interrupt_stops_ssh_and_reports_incomplete(self):
        class InterruptedReader(io.BytesIO):
            def read(self, size=-1):
                if self.tell() >= len(wire(1)) - len(b"END 1\n"):
                    raise KeyboardInterrupt
                return super().read(size)

        class FakeProcess:
            def __init__(self):
                self.stdout = InterruptedReader(wire(2))
                self.terminated = False
                self.killed = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            def wait(self, timeout):
                if not self.killed:
                    raise subprocess.TimeoutExpired("ssh", timeout)
                return -9

        process = FakeProcess()
        with tempfile.TemporaryDirectory(prefix="capture-binary-tests-", dir=capture.DATA_DIRECTORY) as directory:
            with patch.object(capture, "DATA_DIRECTORY", Path(directory)), patch.object(
                    capture, "PipeReader", lambda stream, **kwargs: stream), patch.object(
                    capture.subprocess, "Popen", return_value=process), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(capture.main(["board.local", "--frames", "2"]), 130)
            self.assertTrue(process.terminated)
            self.assertTrue(process.killed)
            saved = next(Path(directory).iterdir()) / "frames.bin"
            self.assertEqual(saved.read_bytes(), PAYLOAD)


if __name__ == "__main__":
    unittest.main()
