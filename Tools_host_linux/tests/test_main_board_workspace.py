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
from PySide6.QtNetwork import QAbstractSocket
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
        self.cruise_storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.cruise_storage.cleanup)
        self.cruise_path_patch = patch("teleop_panel.DEFAULT_CONFIG_PATH", Path(self.cruise_storage.name)/"cruise.json")
        self.cruise_path_patch.start()
        self.addCleanup(self.cruise_path_patch.stop)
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

    def test_main_bypass_is_explicit_and_applies_template_without_starting(self):
        self.host.connect_stream();panel=self.host.board_debug_dialog
        self.wait_for(self.host._teleop_video_ready)
        self.assertFalse(panel.main_bypass_enabled.isChecked())
        self.assertFalse(panel.main_bypass_apply.isEnabled())  # 旧板端不冒充支持。
        data=dict(enabled=False,right=False,yaw_valid=True,revision=0,stage=0,mode=0,control_age_ms=5,
                  target_yaw_dps=30.,measured_yaw_dps=15.,left_mps=0.,right_mps=0.,reason='disabled')
        panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data));self.assertTrue(panel.main_bypass_apply.isEnabled())
        panel.main_bypass_enabled.setChecked(True)
        template={'values':{'right':0,'near_y':65,'route_accel_mmps2':400,'route_decel_mmps2':600},
                  'offsets_mm':[[0,0],[-290.252,90.704],[-281.182,500.685],[29.0252,703.862]]}
        with patch('board_live_panel.read_template',return_value=template):panel.main_bypass_apply.click()
        self.wait_for(lambda:any(c.startswith('MAIN_BYPASS_SET') for c in self.board.commands))
        command=next(c for c in self.board.commands if c.startswith('MAIN_BYPASS_SET'))
        self.assertIn('-290.252 90.704',command);self.assertFalse(any('CRUISE' in c or 'ARM' in c for c in self.board.commands))
        panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data));self.assertEqual(panel._main_bypass_pending,1)
        self.assertTrue(panel.main_bypass_enabled.isChecked())  # 旧回读不能覆盖待确认编辑。
        data.update(enabled=True,revision=1);panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data))
        self.assertIsNone(panel._main_bypass_pending)
        panel._handle_line('MOTION 1 0 1 0 0 0 0 0 0 0')
        self.assertIn('目标 +30.0 / 实测 +15.0','\n'.join(panel.motion_lines()))
        data['mode']=2;panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data));self.assertFalse(panel.main_bypass_apply.isEnabled())

    def test_main_recording_saves_angle_and_speed_log_beside_video(self):
        self.host.connect_stream();self.wait_for(self.host._teleop_video_ready)
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'normal.avi'
            with patch('app.QFileDialog.getSaveFileName',return_value=(str(video),'')):self.host.toggle_recording()
            data=dict(enabled=False,right=False,yaw_valid=True,revision=0,stage=0,mode=2,control_age_ms=5,
                      target_yaw_dps=80.,measured_yaw_dps=65.,left_mps=1.6,right_mps=1.4,reason='disabled')
            self.host.board_debug_dialog._handle_line('MAIN_BYPASS 1 '+json.dumps(data))
            self.host.toggle_recording()
            rows=[json.loads(line) for line in video.with_suffix('.jsonl').read_text().splitlines()]
            sample=next(row for row in rows if row['kind']=='telemetry')
            self.assertEqual(sample['telemetry'],data);self.assertGreater(sample['host_monotonic'],0)
            self.assertTrue(any(row['kind']=='frame' for row in rows));self.assertIsNone(self.host.recording_log)

    def test_left_only_ready_and_point_states_with_visual_start_preflight(self):
        self.host.connect_stream();self.wait_for(self.host._teleop_video_ready)
        panel=self.host.board_debug_dialog;self.assertEqual(panel.main_bypass_direction.count(),1)
        panel._handle_line('PATH 5 43 123457 0 55 160 0 91 33')
        self.assertIn('当前路径无效',self.host.teleop_panel.cruise_start_check())
        panel._handle_line('PATH 5 44 123458 1 55 160 0 91 33')
        data=dict(enabled=True,right=False,yaw_valid=True,revision=1,stage=5,mode=0,control_age_ms=0,
                  target_yaw_dps=0.,measured_yaw_dps=0.,left_mps=0.,right_mps=0.,reason='route_ready',point=0)
        panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data))
        self.assertIn('左绕路径就绪',panel.main_bypass_status.text());self.assertEqual(panel.cruise_start_block_reason(),'')
        for point,label in ((1,'P0→P1'),(2,'P1→P2'),(3,'P2→P3')):
            data.update(stage=1,point=point,mode=2,reason='following')
            panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data));self.assertIn(label,panel.main_bypass_status.text())

        for reason,label in (('recovering_reference','沿终点切线纠偏'),('recovering_lane','按当前道路恢复循迹')):
            data.update(stage=2,point=3,reason=reason)
            panel._handle_line('MAIN_BYPASS 1 '+json.dumps(data))
            self.assertIn(label,panel.main_bypass_status.text())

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
        for _ in range(2):
            self.host.workspace_tabs.setCurrentIndex(1)
            self.assertTrue(self.raw_stream.active)
            self.assertFalse(self.overlay_stream.active)
            self.assertIsNone(self.host.board_debug_dialog.canvas._image)
            self.assertEqual(self.host.board_debug_dialog.socket.state(),
                             QAbstractSocket.ConnectedState)
            count = len(self.board.commands)
            self.wait_for(lambda: len(self.board.commands) > count)  # 仅保留只读诊断。
            self.assertTrue(all(command == "GET" for command in self.board.commands))
            self.assertIsNotNone(self.host.current_frame)
            self.host.workspace_tabs.setCurrentIndex(0)
            self.assertFalse(self.raw_stream.active)
            self.assertFalse(self.host._teleop_video_ready())
            self.wait_for(lambda: self.overlay_stream.active and self.host._teleop_video_ready())
        self.host.workspace_tabs.setCurrentIndex(1)
        self.host.disconnect_stream()
        self.host.workspace_tabs.setCurrentIndex(0)
        self.assertFalse(self.raw_stream.active)
        self.assertFalse(self.overlay_stream.active)

    def test_cropped_board_preview_and_recording_keep_160_by_68_aspect(self):
        overlay = np.full((68, 160, 3), 100, np.uint8)
        cv2.line(overlay, (0, 30), (159, 30), (0, 0, 255), 1)
        cv2.line(overlay, (80, 0), (80, 67), (0, 255, 0), 1)
        self.overlay_stream.data = cv2.imencode(".png", overlay)[1].tobytes()
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        image = self.host.board_debug_dialog.canvas._image
        self.assertEqual((image.width(), image.height()), (160, 68))
        sample = self.host._recording_frame()
        expected = cv2.resize(overlay, (1280, 544), interpolation=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(sample[:544], expected)
        self.assertFalse(self.raw_stream.active)

    def test_board_recording_preserves_scan_lines_without_receiving_raw_stream(self):
        overlay = np.full((240, 320, 3), 100, np.uint8)
        cv2.line(overlay, (10, 100), (310, 100), (0, 0, 255), 3)
        cv2.line(overlay, (160, 10), (160, 230), (0, 255, 0), 3)
        self.overlay_stream.data = cv2.imencode(".png", overlay)[1].tobytes()
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        self.assertFalse(self.raw_stream.active)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "scan.avi")
            with patch("app.QFileDialog.getSaveFileName", return_value=(path, "")) as dialog:
                self.host.toggle_recording()
            self.assertEqual(Path(dialog.call_args.args[2]).parent,
                             Path("/home/hl/图片/智能车/视频录像"))
            self.assertIsNotNone(self.host.recording)
            self.assertFalse(self.raw_stream.active)
            sample = self.host._recording_frame()
            expected = cv2.resize(overlay, (1280, 960), interpolation=cv2.INTER_NEAREST)
            np.testing.assert_array_equal(sample[:700], expected[:700])
            self.wait_for(lambda: self.host.recorded_frames >= 2)
            self.host.resize(1250, 850)
            sample = self.host._recording_frame()
            expected = cv2.resize(overlay, (1280, 960), interpolation=cv2.INTER_NEAREST)
            np.testing.assert_array_equal(sample[:700], expected[:700])
            # 录像期间原图截图临时接收8080，不向扫线视频写入原始帧。
            image_path = str(Path(directory) / "raw.png")
            with patch("app.QFileDialog.getSaveFileName", return_value=(image_path, "")):
                self.host.save_raw_frame()
                self.wait_for(lambda: Path(image_path).exists())
            self.assertFalse(self.raw_stream.active)
            count = self.host.recorded_frames
            self.wait_for(lambda: self.host.recorded_frames > count)
            count = self.host.recorded_frames
            self.host.toggle_recording()
            self.assertIsNone(self.host.recording)
            self.assertTrue(self.overlay_stream.active)
            video = cv2.VideoCapture(path)
            self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), count)
            decoded = 0
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                decoded += 1
                self.assertEqual(frame.shape, (sample.shape[0], 1280, 3))
                footer = frame[-45:]
                self.assertGreater(np.mean(np.max(footer, axis=2) < 40), 0.7)
                self.assertGreater(np.count_nonzero(np.min(footer, axis=2) > 200), 100)
                self.assertGreater(np.count_nonzero((frame[:, :, 2] > 180)
                                                   & (frame[:, :, 1] < 90)), 300)
                self.assertGreater(np.count_nonzero((frame[:, :, 1] > 180)
                                                   & (frame[:, :, 2] < 90)), 300)
            video.release()
            self.assertEqual(decoded, count)
            with patch("app.QFileDialog.getSaveFileName",
                       return_value=(str(Path(directory) / "switch.avi"), "")):
                self.host.toggle_recording()
            self.assertIsNotNone(self.host.recording)
            self.host.workspace_tabs.setCurrentIndex(1)
            self.assertIsNone(self.host.recording)
            self.assertFalse(self.overlay_stream.active)
            self.assertTrue(self.raw_stream.active)

    def test_local_preview_records_gray_original_and_tab_switch_stops(self):
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        self.board.motion_line = b"MOTION 1 5 1 2 300 250 290 240 600 500\n"
        self.host.workspace_tabs.setCurrentIndex(1)
        self.wait_for(self.host._teleop_video_ready)
        self.wait_for(lambda: self.host.board_debug_dialog.motion_data is not None)
        self.assertIn("+600", "\n".join(self.host.board_debug_dialog.motion_lines()))
        self.assertFalse(self.overlay_stream.active)
        with patch("app.analyze") as analyze:
            self.host.refresh_analysis()
            analyze.assert_not_called()
        expected = cv2.cvtColor(self.host.current_frame, cv2.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(self.host._recording_frame()[:240], expected)
        self.assertIsNone(self.host.current_result)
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
            self.assertEqual(frame.shape[1:], (320, 3))
            self.assertGreater(frame.shape[0], 240)
            for channel in range(3):
                np.testing.assert_allclose(frame[:240, :, channel], expected, atol=2)

    def test_recording_uses_live_board_motion_not_manual_pwm_or_form(self):
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        panel = self.host.board_debug_dialog
        self.host.teleop_panel.power_spin.setValue(1600)
        panel._handle_line("MOTION 1 5 1 2 300 250 290 240 600 500")
        with patch("app.QTextDocument") as factory:
            # Capture text on the real rendering path, retaining Qt's actual painter.
            from PySide6.QtGui import QTextDocument
            document = QTextDocument()
            factory.return_value = document
            first = self.host._recording_frame()
            self.assertIn("+600", document.toPlainText())
            self.assertIn("+0.290", document.toPlainText())
            self.assertNotIn("1600", document.toPlainText())
            self.assertNotIn("固定阈值", document.toPlainText())
            panel._handle_line("MOTION 1 5 1 2 400 350 380 340 900 800")
            second = self.host._recording_frame()
            self.assertIn("+900", document.toPlainText())
            self.assertFalse(np.array_equal(first[-100:], second[-100:]))
            panel._motion_at -= 0.6
            self.host._recording_frame()
            self.assertIn("数据过期", document.toPlainText())

    def test_board_recording_requires_fresh_board_image(self):
        self.host.connect_stream()
        self.wait_for(self.host._teleop_video_ready)
        self.host.board_debug_dialog._last_image_at = time.monotonic() - 2
        with patch("app.QMessageBox.information") as notice, \
                patch("app.QFileDialog.getSaveFileName") as dialog:
            self.host.toggle_recording()
            notice.assert_called_once()
            dialog.assert_not_called()
        self.assertIsNone(self.host.recording)
        self.assertFalse(self.raw_stream.active)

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
        panel.bottom.setValue(27)
        QTest.qWait(110)
        self.assertFalse(any(line.startswith("SET ") for line in self.board.commands))
        self.assertIn("点击", panel.status_label.text())
        panel.apply_config()
        self.wait_for(lambda: self.board.config[2] == 27 and panel._pending_apply is None)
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

    def test_board_parameter_import_does_not_send_commands(self):
        panel = self.host.board_debug_dialog
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "board.json"
            names = ("threshold", "auto_threshold", "bottom_skip", "min_width", "max_shift",
                     "lookahead_y", "cross_expand", "ring_expand", "stable_limit")
            payload = {"kind": "board_vision", "version": 3,
                       "parameters": dict(zip(names, (120, 0, 27, 6, 18, 58, 15, 13, 4)))}
            path.write_text(json.dumps(payload))
            with patch("board_vision_panel.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                panel.load_config()
            self.assertEqual(panel.lookahead.value(), 36)
            self.assertFalse(panel.auto.isChecked())
            self.assertFalse(self.board.commands)
            panel.save_config() # 离线不能谎报两端都已保存。
            self.assertIn("请连接板端后保存", panel.status_label.text())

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

    def test_old_board_parameter_file_rejected_without_changing_native_form(self):
        panel = self.host.board_debug_dialog
        original = panel._values()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old_board.json"
            path.write_text(json.dumps({"kind": "board_vision", "version": 1,
                                        "parameters": {"bottom_skip": 55}}))
            with patch("board_vision_panel.QFileDialog.getOpenFileName", return_value=(str(path), "")), \
                    patch("board_vision_panel.QMessageBox.warning") as warning:
                panel.load_config()
            warning.assert_called_once()
        self.assertEqual(panel._values(), original)
        self.assertFalse(self.board.commands)


if __name__ == "__main__":
    unittest.main()
