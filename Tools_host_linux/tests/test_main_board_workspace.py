"""Main-window board integration with loopback diagnostics and synthetic frames."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import VisionHost
from Tools_host_linux.tests.test_board_vision_panel import FakeVisionBoard


class FakeStream:
    def __init__(self, color):
        self.data = cv2.imencode(".png", np.full((240, 320, 3), color, np.uint8))[1].tobytes()
        self.active = False
        self.address = None

    def start(self, address):
        self.active = True
        self.address = address

    def stop(self):
        self.active = False

    def latest(self, sequence):
        return (sequence + 1, self.data, "模拟实时图像") if self.active else (sequence, None, "已停止")


class MainBoardWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def setUp(self):
        self.board = FakeVisionBoard()
        self.settings = patch("app.QSettings")
        self.settings.start().return_value.value.return_value = None
        self.raw_stream = FakeStream((20, 30, 40))
        self.overlay_stream = FakeStream((0, 255, 255))
        self.raw_patch = patch("app.MjpegStream", return_value=self.raw_stream)
        self.overlay_patch = patch("board_vision_panel.MjpegStream", return_value=self.overlay_stream)
        self.raw_patch.start()
        self.overlay_patch.start()
        self.host = VisionHost()
        self.host.board_debug_dialog.debug_port = self.board.server.serverPort()
        self.host.url_edit.setText("127.0.0.1")
        self.host.show()

    def tearDown(self):
        self.host.close()
        self.board.close()
        self.overlay_patch.stop()
        self.raw_patch.stop()
        self.settings.stop()
        QTest.qWait(5)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 1
        while not predicate() and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(predicate())

    def test_default_main_view_uses_board_overlay_without_local_analysis(self):
        self.assertEqual(self.host.workspace_tabs.currentIndex(), 0)
        panel = self.host.board_debug_dialog
        self.assertFalse(panel.isWindow())
        self.assertFalse(panel.source_controls.isVisible())
        self.assertFalse(self.host.local_view_controls.isVisible())
        with patch("app.analyze") as local_analyze:
            self.host.connect_stream()
            self.wait_for(lambda: panel.canvas._image is not None
                          and "偏差 +0.5 px" in panel.path_label.text())
            local_analyze.assert_not_called()
        self.assertFalse(self.raw_stream.active)
        self.assertIsNone(self.raw_stream.address)
        self.assertEqual(self.overlay_stream.address, "http://127.0.0.1:8081/stream")
        pixel = panel.canvas._image.toImage().pixelColor(100, 100)
        self.assertEqual((pixel.red(), pixel.green(), pixel.blue()), (255, 255, 0))
        self.assertIsNone(self.host.current_frame)
        self.assertIn("偏差 +0.5 px", panel.path_label.text())
        self.assertFalse(panel.threshold.isEnabled())
        self.assertTrue(self.host._teleop_video_ready())
        panel._last_image_at = time.monotonic() - 2
        self.assertFalse(self.host._teleop_video_ready())

    def test_raw_frame_is_requested_once_and_preview_tab_can_keep_it_running(self):
        self.host.connect_stream()
        self.wait_for(lambda: self.overlay_stream.active)
        self.assertFalse(self.raw_stream.active)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "raw.png")
            with patch("app.QFileDialog.getSaveFileName", return_value=(path, "")):
                self.host.save_raw_frame()
                self.assertTrue(self.raw_stream.active)
                self.wait_for(lambda: Path(path).exists())
            saved = cv2.imread(path)
            self.assertEqual(tuple(saved[100, 100]), (20, 30, 40))
        self.assertFalse(self.raw_stream.active)
        self.assertIsNone(self.host._pending_raw_action)
        self.host.workspace_tabs.setCurrentIndex(1)
        self.assertTrue(self.raw_stream.active)
        self.host.workspace_tabs.setCurrentIndex(0)
        self.assertFalse(self.raw_stream.active)

    def test_recording_contains_scan_lines_and_all_data_without_raw_stream(self):
        overlay = np.full((240, 320, 3), (0, 255, 255), np.uint8)
        cv2.line(overlay, (10, 100), (310, 100), (0, 0, 255), 4)
        cv2.line(overlay, (160, 10), (160, 230), (0, 255, 0), 4)
        self.overlay_stream.data = cv2.imencode(".png", overlay)[1].tobytes()
        self.board.system_line = b"SYSTEM 1 1000 8050 71680 387072\n"
        self.host.connect_stream()
        self.wait_for(lambda: self.host._teleop_video_ready()
                      and self.host.board_debug_dialog.applied_config is not None)
        panel = self.host.board_debug_dialog
        panel.lookahead.setValue(71)
        from PySide6.QtGui import QTextDocument
        notes = QTextDocument()
        with patch("app.QTextDocument", return_value=notes):
            sample = self.host._recording_frame()
        self.assertIn("板端已应用参数", notes.toPlainText())
        self.assertIn("前瞻行数=65", notes.toPlainText())
        self.assertIn("前瞻行数=71", notes.toPlainText())
        self.assertIn("CPU：80.5%", notes.toPlainText())
        self.assertIn("PWM", notes.toPlainText())
        self.assertIn(panel.result_label.text(), notes.toPlainText())
        self.assertIn(panel.path_label.text(), notes.toPlainText())
        # 视频只有完整的4:3摄像头画面，扫线保持原图坐标；没有界面或额外拼图。
        self.assertEqual(sample.shape, (960, 1280, 3))
        self.assertEqual(tuple(sample[100, 100]), (0, 255, 255))
        self.assertEqual(tuple(sample[400, 200]), (0, 0, 255))
        self.assertEqual(tuple(sample[100, 640]), (0, 255, 0))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "scan.avi")
            with patch("app.QFileDialog.getSaveFileName", return_value=(path, "")):
                self.host.toggle_recording()
                self.wait_for(lambda: self.host.recording is not None)
            self.assertFalse(self.raw_stream.active)
            self.assertTrue(self.host.recording_board)
            self.wait_for(lambda: self.host.recorded_frames >= 2)
            self.host.resize(1250, 850)
            count = self.host.recorded_frames
            self.wait_for(lambda: self.host.recorded_frames > count)
            resized = self.host._recording_frame()
            np.testing.assert_array_equal(sample[:700], resized[:700])
            self.host.toggle_recording()
            self.assertIsNone(self.host.recording)
            self.assertFalse(self.raw_stream.active)
            video = cv2.VideoCapture(path)
            ok, frame = video.read()
            video.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape, (960, 1280, 3))
            np.testing.assert_allclose(frame[100, 100], (0, 255, 255), atol=8)
            self.assertGreater(np.count_nonzero((frame[:, :, 2] > 180)
                                               & (frame[:, :, 1] < 90)), 300)
            self.assertGreater(np.count_nonzero((frame[:, :, 1] > 180)
                                               & (frame[:, :, 2] < 90)), 300)
            # 编码后的参数区仍是纯黑背景、白色文字，不透出摄像头底图。
            footer = frame[-100:]
            self.assertGreater(np.mean(np.max(footer, axis=2) < 40), 0.7)
            self.assertGreater(np.count_nonzero(np.min(footer, axis=2) > 200), 100)
            self.assertLess(np.max(footer[:, -10:]), 10)

    def test_local_preview_recording_and_tab_switch_stop(self):
        self.host.workspace_tabs.setCurrentIndex(1)
        self.host.url_edit.setText("http://127.0.0.1:8080/stream")
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        # 即使界面只勾选原图，录像仍直接使用原画面上的本机扫线结果。
        self.host.view_checks["overlay"].setChecked(False)
        sample = self.host._recording_frame()
        target_y = self.host.current_result.target_row * 4
        self.assertEqual(tuple(sample[target_y, 100]), (0, 0, 255))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "preview.avi")
            with patch("app.QFileDialog.getSaveFileName", return_value=(path, "")):
                self.host.toggle_recording()
            self.wait_for(lambda: self.host.recorded_frames >= 2)
            self.host.workspace_tabs.setCurrentIndex(0)
            self.assertIsNone(self.host.recording)
            video = cv2.VideoCapture(path)
            ok, frame = video.read()
            video.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape, (960, 1280, 3))

    def test_cancel_raw_operation_or_disconnect_clears_pending_request(self):
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        with patch("app.QFileDialog.getSaveFileName", return_value=("", "")):
            self.host.toggle_recording()
            self.wait_for(lambda: self.host._pending_raw_action is None)
        self.assertIsNone(self.host.recording)
        self.assertFalse(self.raw_stream.active)
        self.host.save_raw_frame()
        self.host.disconnect_stream()
        self.assertIsNone(self.host._pending_raw_action)
        self.assertFalse(self.raw_stream.active)
        self.host.connect_stream()
        self.host.save_raw_frame()
        self.host.close()
        self.assertIsNone(self.host._pending_raw_action)
        self.assertFalse(self.raw_stream.active)
        self.assertFalse(self.host.stream_timer.isActive())

    def test_parameter_edit_requires_apply_and_source_switch_clears_board(self):
        self.host.connect_stream()
        panel = self.host.board_debug_dialog
        self.wait_for(lambda: panel.apply_button.isEnabled())
        panel.bottom.setValue(55)
        QTest.qWait(110)
        self.assertFalse(any(line.startswith("SET ") for line in self.board.commands))
        self.assertIn("点击", panel.status_label.text())
        panel.apply_config()
        self.wait_for(lambda: self.board.config[2] == 55 and panel._pending_apply is None)
        self.host.open_demo()
        self.assertEqual(self.host.workspace_tabs.currentIndex(), 1)
        self.assertIsNotNone(self.host.current_result)
        self.assertFalse(self.overlay_stream.active)
        self.assertIsNone(panel.canvas._image)
        self.assertFalse(self.host._teleop_video_ready())

    def test_teleop_requires_visible_live_image_not_background_raw_stream(self):
        self.host.connect_stream()
        panel = self.host.board_debug_dialog
        self.wait_for(lambda: panel.canvas._image is not None)
        self.host.last_frame_at = time.monotonic() - 2
        self.host.current_frame = None
        self.assertTrue(self.host._teleop_video_ready())
        panel._last_image_at = time.monotonic() - 2
        self.assertFalse(self.host._teleop_video_ready())
        panel._last_image_at = time.monotonic()
        panel.canvas._image = None
        self.assertFalse(self.host._teleop_video_ready())

        self.host.workspace_tabs.setCurrentIndex(1)
        self.assertFalse(self.host._teleop_video_ready())
        self.host.current_frame = np.zeros((240, 320, 3), np.uint8)
        self.assertFalse(self.host._teleop_video_ready())
        self.host.last_frame_at = time.monotonic()
        self.assertTrue(self.host._teleop_video_ready())
        self.host.source_mode = "image"
        self.assertFalse(self.host._teleop_video_ready())

    def test_board_parameter_file_round_trip_does_not_send_commands(self):
        panel = self.host.board_debug_dialog
        panel.bottom.setValue(55)
        panel.auto.setChecked(False)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "board.json")
            with patch("board_vision_panel.QFileDialog.getSaveFileName", return_value=(path, "")):
                panel.save_config()
            payload = json.loads(Path(path).read_text())
            self.assertEqual(payload["kind"], "board_vision")
            self.assertEqual(payload["parameters"]["bottom_skip"], 55)
            panel.bottom.setValue(50)
            panel.auto.setChecked(True)
            with patch("board_vision_panel.QFileDialog.getOpenFileName", return_value=(path, "")):
                panel.load_config()
            self.assertEqual(panel.bottom.value(), 55)
            self.assertFalse(panel.auto.isChecked())
            self.assertTrue(panel.threshold.isEnabled())
            self.assertFalse(self.board.commands)

    def test_preview_parameter_file_rejected_without_changing_board_form(self):
        panel = self.host.board_debug_dialog
        original = panel._values()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.json"
            path.write_text(json.dumps({"version": 1, "parameters": {"threshold": 10}}))
            with patch("board_vision_panel.QFileDialog.getOpenFileName", return_value=(str(path), "")), \
                    patch("board_vision_panel.QMessageBox.warning") as warning:
                panel.load_config()
            warning.assert_called_once()
        self.assertEqual(panel._values(), original)


if __name__ == "__main__":
    unittest.main()
