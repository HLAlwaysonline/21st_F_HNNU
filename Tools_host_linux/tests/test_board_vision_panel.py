"""Loopback board diagnostics; no hardware or motor is contacted."""

import os
import sys
import time
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtNetwork import QHostAddress, QTcpServer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import FrameCanvas
from board_vision_panel import BoardVisionDialog


class FakeVisionBoard:
    def __init__(self):
        self.server = QTcpServer()
        assert self.server.listen(QHostAddress.LocalHost, 0)
        self.server.newConnection.connect(self.accept)
        self.client = None
        self.buffer = bytearray()
        self.commands = []
        self.config = (120, 1, 25, 6, 18, 33, 15, 13, 4)
        self.system_line = None
        self.send_state = True
        self.camera_line = None
        self.motion_line = None

    def accept(self):
        self.client = self.server.nextPendingConnection()
        self.client.readyRead.connect(self.read)
        self.client.write(b"BOARDVISION 5\n")

    def read(self):
        self.buffer.extend(bytes(self.client.readAll()))
        while b"\n" in self.buffer:
            raw, _, rest = self.buffer.partition(b"\n")
            self.buffer = bytearray(rest)
            command = raw.decode("ascii")
            self.commands.append(command)
            if command.startswith(("SET5 ", "SAVE5 ")):
                self.config = tuple(map(int, command.split()[1:]))
                if command.startswith("SAVE5 "):
                    self.client.write(("SAVED 5 " + " ".join(map(str, self.config)) + "\n").encode())
            if not self.send_state:
                continue
            self.client.write(("STATE 5 42 119 94 50 110 50 35 125 "
                               "33 15 15 1 " +
                               " ".join(map(str, self.config)) + "\n").encode("ascii"))
            self.client.write(b"PATH 5 42 123456 1 50 161 1 91 33\n")
            if self.system_line:
                self.client.write(self.system_line)
            if self.camera_line:
                self.client.write(self.camera_line)
            if self.motion_line:
                self.client.write(self.motion_line)

    def close(self):
        if self.client:
            self.client.abort()
        self.server.close()


class BoardVisionPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir="/home/hl/05_AI/01_codex/03_Data/host-rules-20261023")
        self.config_path = Path(self.directory.name) / "params.json"
        self.board = FakeVisionBoard()
        self.dialog = BoardVisionDialog(FrameCanvas, debug_port=self.board.server.serverPort(),
                                        image_port=65530, config_path=self.config_path)
        self.dialog.host_edit.setText("127.0.0.1")
        self.dialog.show()

    def tearDown(self):
        self.dialog.close()
        self.board.close()
        QTest.qWait(5)
        self.directory.cleanup()

    def test_camera_fps_requires_board_support_and_confirms_driver_value(self):
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.apply_button.isEnabled())
        self.assertFalse(self.dialog.camera_apply.isEnabled())
        self.board.camera_line = b"CAMERA 1 0 90 90000 2\n"
        self.wait_for(lambda: self.dialog.camera_apply.isEnabled())
        self.dialog.camera_fps.setValue(60)
        self.board.camera_line = b"CAMERA 1 1 60 90000 1\n"
        self.dialog.camera_apply.click()
        self.dialog._handle_line("CAMERA 1 0 90 90000 2")
        self.assertTrue(self.dialog._camera_pending)
        self.assertFalse(self.dialog.camera_apply.isEnabled())
        self.wait_for(lambda: "CAMERA_FPS 60" in self.board.commands)
        self.assertFalse(self.dialog.camera_apply.isEnabled())
        self.board.camera_line = b"CAMERA 1 1 60 29970 2\n"
        self.wait_for(lambda: self.dialog.camera_apply.isEnabled())
        self.assertIn("29.97 FPS", self.dialog.camera_status_label.text())
        self.assertEqual(self.dialog.camera_fps.value(), 60)
        self.dialog._handle_line("ERR camera_moving")
        self.assertIn("先停车", self.dialog.camera_status_label.text())
        self.dialog.disconnect_board()
        self.assertFalse(self.dialog.camera_apply.isEnabled())

    def test_motion_is_board_data_and_expires_without_invented_values(self):
        self.dialog._handle_line("MOTION 1 5 1 2 300 250 290 240 600 -500")
        text = "\n".join(self.dialog.motion_lines())
        self.assertIn("+0.300", text)
        self.assertIn("+0.290", text)
        self.assertIn("-500", text)
        self.dialog._motion_at -= 0.6
        self.assertIn("数据过期", "\n".join(self.dialog.motion_lines()))
        self.assertNotIn("+0.300", "\n".join(self.dialog.motion_lines()))
        self.dialog._handle_line("MOTION 1 5 1 3 0 0 10 -10 -200 200")
        self.assertEqual(self.dialog.motion_data[1], 3)
        self.assertIn("-200", "\n".join(self.dialog.motion_lines()))
        self.dialog._handle_line("MOTION 1 5 1 4 60 -60 10 -10 200 -200")
        self.assertEqual(self.dialog.motion_data[1], 4)
        self.assertIn("+0.060", "\n".join(self.dialog.motion_lines()))
        self.dialog._handle_line("MOTION 1 5 1 5 0 0 10 -10 -200 200")
        self.assertEqual(self.dialog.motion_data[1], 5)
        self.assertIn("制动中", "\n".join(self.dialog.motion_lines()))

        self.dialog.disconnect_board()
        self.assertIsNone(self.dialog.motion_data)

    def test_scan_window_defaults(self):
        self.assertEqual(self.dialog.bottom.value(), 27)
        self.assertEqual(self.dialog.lookahead.value(), 36)
        self.assertEqual(self.dialog.lookahead.maximum(), 36)
        self.assertEqual(self.dialog.lookahead.minimum(), 18)
        self.assertTrue(self.dialog.lookahead.isReadOnly())
        self.assertTrue(self.dialog._valid_values(self.dialog._values()))
        self.assertIn("不受前瞻行截断", self.dialog.lookahead.toolTip())

    def wait_for(self, predicate, timeout=800):
        deadline = time.monotonic() + timeout / 1000
        while not predicate() and time.monotonic() < deadline:
            QTest.qWait(5)
        self.assertTrue(predicate(), self.dialog.status_label.text())

    def test_save_roundtrip_survives_host_restart(self):
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.apply_button.isEnabled())
        self.dialog.lookahead.setValue(48)
        self.dialog.save_config()
        self.wait_for(self.config_path.exists)
        saved = json.loads(self.config_path.read_text())
        self.assertEqual(saved["parameters"]["lookahead_y"], 36)
        self.assertEqual(saved["lookahead_mode"], "adaptive_y_43_61")
        self.assertEqual(saved["version"], 5)
        self.assertEqual(saved["lookahead_coordinates"], "cropped")
        replacement = BoardVisionDialog(FrameCanvas, config_path=self.config_path)
        self.assertEqual(replacement.lookahead.value(), 36)
        replacement.close()
        self.assertEqual(self.board.config[5], 119 - self.board.config[2] - 61)

    def test_actual_row_does_not_change_saved_policy(self):
        self.dialog._handle_line("PATH 5 43 123457 1 45 162 2 0 30")
        self.assertEqual(self.dialog.lookahead.value(), 20)
        self.assertEqual(self.dialog._values()[5], 31)
        self.dialog._handle_line("PATH 5 43 123457 1 43 162 2 0 30")
        self.assertEqual(self.dialog.lookahead.value(), 18)
        self.dialog._handle_line("PATH 5 43 123457 1 42 162 2 0 30")
        self.assertEqual(self.dialog.lookahead.value(), 18)
        self.dialog._handle_line("PATH 5 43 123457 1 35 162 2 0 30")
        self.assertEqual(self.dialog.lookahead.value(), 18)
        self.assertEqual(self.dialog._values()[5], 31)  # 实际行不写成固定前瞻。
        self.dialog._handle_line("PATH 5 43 123457 1 34 162 2 0 30")
        self.assertEqual(self.dialog.lookahead.value(), 18)
        self.dialog._handle_line("PATH 5 44 123458 0 61 0 0 0 0")
        self.assertEqual(self.dialog.lookahead.value(), 36)
        self.assertIn("无效", self.dialog.path_label.text())
        self.dialog._handle_line("PATH 5 45 123459 1 70 162 2 0 30")
        self.assertEqual(self.dialog.lookahead.value(), 36)

    def test_v4_file_migrates_to_new_automatic_range(self):
        names = ("threshold", "auto_threshold", "bottom_skip", "min_width", "max_shift",
                 "lookahead_y", "cross_expand", "ring_expand", "stable_limit")
        payload = {"kind": "board_vision", "version": 4, "lookahead_mode": "adaptive_y_45_55",
                   "parameters": dict(zip(names, (130, 0, 27, 6, 18, 55, 15, 13, 4)))}
        self.config_path.write_text(json.dumps(payload))
        self.dialog._read_config(self.config_path)
        self.assertEqual(self.dialog.lookahead.value(), 36)
        self.assertTrue(self.dialog.lookahead.isReadOnly())
        self.assertEqual(self.dialog._values()[5], 31)
        self.assertEqual(self.dialog.threshold.value(), 130)
        payload.update(version=5, lookahead_mode="adaptive_y_45_61", lookahead_coordinates="cropped")
        payload["parameters"]["lookahead_y"] = 36
        self.config_path.write_text(json.dumps(payload))
        self.dialog._read_config(self.config_path)
        self.assertEqual(self.dialog.lookahead.minimum(), 18)
        self.assertEqual(self.dialog.lookahead.value(), 36)

    def test_local_save_failure_stays_visible_after_board_state(self):
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.apply_button.isEnabled())
        self.dialog.lookahead.setValue(48)
        with patch("board_vision_panel.QSaveFile") as factory:
            factory.return_value.open.return_value = True
            factory.return_value.write.side_effect = lambda data: len(data)
            factory.return_value.commit.return_value = False
            factory.return_value.errorString.return_value = "test disk failure"
            self.dialog.save_config()
            self.wait_for(lambda: self.dialog._pending_save is None)
        self.assertIn("电脑保存失败", self.dialog.save_status_label.text())
        self.dialog._poll()
        QTest.qWait(20)
        self.assertIn("电脑保存失败", self.dialog.save_status_label.text())
        self.assertFalse(self.config_path.exists())

    def test_reads_board_result_and_applies_actual_config(self):
        self.dialog.connect_board()
        self.wait_for(lambda: "第 42 帧" in self.dialog.result_label.text())
        self.assertIn("十字候选", self.dialog.result_label.text())
        self.assertIn("起点 y=69", self.dialog.result_label.text())
        self.assertIn("远端参考行 y=25", self.dialog.result_label.text())
        self.assertIn("偏差 +0.5 px", self.dialog.path_label.text())
        self.assertEqual(self.dialog.bottom.value(), 25)
        self.dialog.bottom.setValue(27)
        self.dialog.cross.setValue(17)
        self.dialog.lookahead.setValue(60)
        self.dialog.apply_config()
        self.wait_for(lambda: any(line.startswith("SET5 120 1 27 6 18 31 17 13 4")
                                  for line in self.board.commands))
        self.wait_for(lambda: self.board.config[2] == 27 and
                      self.dialog._pending_apply is None)
        self.assertIn("持久保存", self.dialog.status_label.text())

    def test_unanswered_diagnostics_do_not_accumulate_get_requests(self):
        self.board.send_state = False
        self.dialog.connect_board()
        self.wait_for(lambda: "GET" in self.board.commands)
        self.dialog.timer.stop()
        for _ in range(20):
            self.dialog._poll()
        QTest.qWait(20)
        self.assertEqual(self.board.commands, ["GET"])
        # 真实套接字收到迟到的合法状态后，下一轮才允许再请求。
        self.board.client.write(("STATE 5 42 119 94 50 110 50 35 125 33 15 15 1 "
                                + " ".join(map(str, self.board.config)) + "\n").encode())
        self.wait_for(lambda: self.dialog.applied_config is not None)
        self.dialog._poll()
        self.wait_for(lambda: len(self.board.commands) == 2)

    def test_invalid_combination_is_not_sent(self):
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.apply_button.isEnabled())
        self.dialog.bottom.setValue(93)
        self.dialog.lookahead.setValue(65)
        self.dialog.apply_config()
        self.assertIn("裁切后的起扫行必须大于36", self.dialog.status_label.text())
        self.assertFalse(any(line.startswith("SET5 ") for line in self.board.commands))

    def test_stalled_diagnostics_reconnect_without_reapplying_parameters(self):
        self.board.send_state = False
        self.dialog.connect_board()
        self.wait_for(lambda: "GET" in self.board.commands)
        self.dialog.threshold.setValue(137)
        self.dialog._request_sent_at = time.monotonic() - 4
        self.dialog._poll()
        self.assertTrue(self.dialog.retry_timer.isActive())
        self.board.send_state = True
        self.dialog._retry_connection()
        self.wait_for(lambda: self.dialog.applied_config is not None)
        self.assertEqual(self.dialog.threshold.value(), 137)
        self.assertFalse(any(line.startswith("SET5 ") for line in self.board.commands))
        self.dialog.disconnect_board()
        self.assertFalse(self.dialog.retry_timer.isActive())
        self.assertFalse(self.dialog._want_connection)

    def test_single_border_path_does_not_claim_measured_width(self):
        self.dialog._handle_line("PATH 5 43 123457 1 50 162 2 0 30")
        self.assertIn("偏差 +1.0 px", self.dialog.path_label.text())
        self.assertIn("赛道宽度未测（推断路径）", self.dialog.path_label.text())
        self.assertNotIn("宽度 0px", self.dialog.path_label.text())

    def test_old_pixel_protocol_cannot_enable_native_parameters(self):
        before = self.dialog.path_label.text()
        self.dialog._handle_line("PATH 1 43 123457 1 130 324 4 0 60")
        self.assertEqual(self.dialog.path_label.text(), before)
        self.dialog._handle_line("STATE 1 42 119 189 100 220 124 70 250 66 30 30 1 "
                                 + " ".join(map(str, self.board.config)))
        self.assertIsNone(self.dialog.applied_config)
        self.assertFalse(self.dialog.apply_button.isEnabled())
        self.assertIn("V5", self.dialog.status_label.text())
        self.dialog._handle_line("STATE 3 42 119 94 50 110 65 35 125 33 15 15 1 "
                                 + " ".join(map(str, self.board.config)))
        self.assertFalse(self.dialog.apply_button.isEnabled())

    def test_image_refresh_is_independent_of_diagnostic_requests(self):
        self.assertEqual(self.dialog.image_timer.interval(), 33)
        self.assertEqual(self.dialog.timer.interval(), 100)
        # Stop periodic requests before connecting so none can already be in flight
        # when measuring the image-only refresh below.
        self.dialog.timer.stop()
        self.dialog.image_timer.stop()
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.apply_button.isEnabled())
        before = len(self.board.commands)
        jpeg = cv2.imencode(".jpg", np.full((120, 160, 3), 150, np.uint8))[1].tobytes()
        self.dialog._image_fps_since = time.monotonic() - 1.05
        with patch.object(self.dialog.stream, "latest", return_value=(1, jpeg, "实时图像")):
            self.dialog._poll_image()
        QTest.qWait(20)
        self.assertIsNotNone(self.dialog.canvas._image)
        self.assertEqual((self.dialog.canvas._image.width(), self.dialog.canvas._image.height()), (160,120))
        self.assertEqual(len(self.board.commands), before)
        self.assertGreater(self.dialog.image_fps, 0)
        self.assertLess(self.dialog.image_fps, 2)  # One decoded frame, not the target 30 FPS.
        self.dialog._poll()
        self.wait_for(lambda: len(self.board.commands) > before)
        self.assertEqual(self.board.commands[-1], "GET")

    def test_resource_telemetry_shows_cpu_and_memory_then_clears_when_stale(self):
        self.board.system_line = b"SYSTEM 1 1000 3500 196608 262144\n"
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.cpu_bar.value() == 3500)
        self.assertEqual(self.dialog.cpu_bar.format(), "CPU：35.0%")
        self.assertEqual(self.dialog.memory_bar.value(), 7500)
        self.assertIn("192 / 总计 256 MiB", self.dialog.system_status_label.text())
        self.dialog.timer.stop()
        self.dialog._last_system_at = time.monotonic() - 4
        self.dialog._poll()
        self.assertEqual(self.dialog.cpu_bar.format(), "CPU：—")
        self.assertIn("未更新", self.dialog.system_status_label.text())
        self.dialog._handle_line("SYSTEM 1 1000 3500 196608 262144")
        self.assertEqual(self.dialog.cpu_bar.format(), "CPU：—")
        self.dialog._handle_line("SYSTEM 1 2000 2000 131072 262144")
        self.assertEqual(self.dialog.cpu_bar.value(), 2000)
        self.assertEqual(self.dialog.memory_bar.value(), 5000)
        self.dialog.disconnect_board()
        self.assertEqual(self.dialog.memory_bar.format(), "内存：—")

    def test_unknown_invalid_and_unsupported_system_metrics_are_not_zero_usage(self):
        self.dialog._handle_line("SYSTEM 1 1000 -1 -1 -1")
        self.assertIn("不可用", self.dialog.cpu_bar.format())
        self.assertEqual(self.dialog.memory_bar.format(), "内存：不可用")
        self.dialog._handle_line("SYSTEM 1 2000 15000 1 10")
        self.assertEqual(self.dialog._last_system_timestamp, 1000)
        self.dialog._handle_line("SYSTEM 1 2000 10 20 10")
        self.assertEqual(self.dialog._last_system_timestamp, 1000)
        self.dialog.connect_board()
        self.wait_for(lambda: self.dialog.apply_button.isEnabled())
        self.dialog._connected_at = time.monotonic() - 4
        self.dialog._poll()
        self.assertEqual(self.dialog.cpu_bar.format(), "CPU：—")
        self.assertIn("需更新", self.dialog.system_status_label.text())


if __name__ == "__main__":
    unittest.main()
