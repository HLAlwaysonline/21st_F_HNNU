"""Qt窗口到真实C++轮速控制器；无相机和IMU输入。"""
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from teleop_panel import TeleopPanel


@unittest.skipUnless(os.environ.get("SPEED_LOOP_SERVER"), "先构建speed_loop_test")
class SpeedLoopDialogTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.storage = tempfile.TemporaryDirectory()
        self.path = Path(self.storage.name) / "host.json"
        self.process = subprocess.Popen([os.environ["SPEED_LOOP_SERVER"], "--serve"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertTrue(select.select([self.process.stdout], [], [], 3)[0])
        line = self.process.stdout.readline().strip()
        self.assertTrue(line.startswith("LISTEN "), line)
        self.window = QWidget(); layout = QVBoxLayout(self.window)
        self.panel = TeleopPanel(self.window, lambda: False, self.path)
        layout.addWidget(self.panel)
        self.panel.host_edit.setText("127.0.0.1")
        self.panel.port_spin.setValue(int(line.split()[1]))
        self.window.show(); QTest.qWait(20)
        self.panel.connect_button.click()
        self.wait(lambda: self.panel._tuning_known and self.panel._board_mode == 0)
        self.panel.speed_test_button.click()
        self.dialog = self.panel.speed_test_dialog

    def tearDown(self):
        self.panel.shutdown(); self.window.close()
        self.process.terminate()
        _, errors = self.process.communicate(timeout=3)
        self.assertEqual(self.process.returncode, 0, errors)
        self.storage.cleanup(); QTest.qWait(10)

    def wait(self, predicate):
        end = time.monotonic() + 3
        while not predicate() and time.monotonic() < end: QTest.qWait(5)
        self.assertTrue(predicate(), self.panel.status_label.text() + self.panel.tuning_label.text())

    def start(self, target=0.5):
        self.dialog.target_spin.setValue(target)
        self.dialog.pid_spins[0].setValue(1000)
        self.dialog.pid_spins[1].setValue(0)
        self.dialog.pid_spins[2].setValue(0)
        self.dialog.apply_button.click()
        self.wait(lambda: self.panel._armed and not self.panel._arming and self.panel._board_mode == 3)

    def test_no_visual_input_zero_target_and_save_pid_after_stopping(self):
        self.assertEqual(self.dialog.target_spin.minimum(), 0)
        self.assertFalse(self.panel._armed) # 打开窗口不能自动运行。
        self.start()
        QTest.qWait(500) # 超过看门狗期限，Qt持续发送独立测试心跳。
        self.assertTrue(self.panel._armed)
        self.assertIn("左 +500 / 右 +500", self.dialog.motor_label.text())
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertTrue(all(not button.isEnabled() for button in self.panel.direction_buttons.values()))
        self.assertTrue(self.panel._tuning_dirty) # 运行时不能写盘/重配巡航。
        self.dialog.target_spin.setValue(0)
        self.dialog.apply_button.click()
        self.wait(lambda: not self.panel._arming and "目标左+0.000/右+0.000" in self.dialog.motor_label.text())
        self.assertTrue(self.panel._armed) # 零目标仍保持速度闭环。
        self.assertIn("左 +0 / 右 +0", self.dialog.motor_label.text())
        self.dialog.close()
        self.wait(lambda: not self.panel._armed and not self.panel._disarming and not self.panel._tuning_dirty)
        self.assertEqual(self.panel._board_tuning[6:9], (1000, 0, 0))
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved["test_target_mps"], 0)
        self.assertEqual(saved["values"][6:9], [1000, 0, 0])

    def test_disconnect_stops_test_and_requires_explicit_restart(self):
        self.start()
        self.panel.connect_button.click()
        self.assertFalse(self.panel._armed)
        self.assertFalse(self.panel._active_speed_test)
        self.panel.connect_button.click()
        self.wait(lambda: self.panel._tuning_known and self.panel._board_mode == 0)
        self.assertFalse(self.panel._armed)
        self.assertIn("左 +0 / 右 +0", self.panel.motor_label.text())

    def test_invalid_pid_never_starts(self):
        for spin in self.dialog.pid_spins: spin.setValue(0)
        self.dialog.apply_button.click(); QTest.qWait(100)
        self.assertFalse(self.panel._armed)
        self.assertIn("不能同时为0", self.dialog.status_label.text())

    def test_main_yaw_feedback_without_opening_yaw_window(self):
        self.dialog.close()
        self.wait(lambda: "实测 +0.00" in self.panel.yaw_label.text())
        self.assertIsNone(self.panel.yaw_test_dialog)
        self.assertFalse(self.panel._armed)
        seq = self.panel._motor_seq
        self.panel._handle_line(f"YAW {seq} 1 2000 -1250")
        text = self.panel.yaw_label.text()
        self.assertIn("目标 +20.00 / 实测 -12.50 / 误差 +32.50", text)
        self.assertIn("目标上限±720", text)
        self.panel._yaw_stamp = time.monotonic() - 1
        self.panel._refresh_controls()
        self.assertIn("数据过期", self.panel.yaw_label.text())
        self.assertNotIn("-12.50", self.panel.yaw_label.text())
        self.panel._handle_line(f"YAW {seq} 0 0 0")
        self.assertIn("失效", self.panel.yaw_label.text())
        self.wait(lambda: "实测 +0.00" in self.panel.yaw_label.text())
        self.panel.connect_button.click()
        self.assertIn("未连接", self.panel.yaw_label.text())

    def test_angle_targets_fixed_speed_pid_and_close(self):
        self.dialog.close()
        saved = self.panel._board_tuning
        self.panel.yaw_test_button.click()
        yaw = self.panel.yaw_test_dialog
        self.assertFalse(self.panel._armed)
        self.assertEqual(yaw.values(), (0, 300, 0, 100, 2000))
        self.assertEqual((yaw.target_spin.minimum(), yaw.target_spin.maximum()), (-360, 360))
        for index, target in enumerate((0, 90, -90, 360, -360, 0)):
            yaw.target_spin.setValue(target)
            yaw.apply_button.click()
            self.wait(lambda: self.panel._armed and not self.panel._arming and self.panel._board_mode == 4)
            self.wait(lambda: f"目标 {target:+.2f}" in yaw.angle_label.text())
            rate = max(-20, min(20, target))
            self.wait(lambda: f"目标 {rate:+.2f}" in yaw.yaw_label.text())
            self.assertEqual(self.panel.yaw_label.text(), yaw.yaw_label.text())
            expected = rate * .003
            right = -expected if expected else 0.0
            self.wait(lambda: f"目标左{expected:+.3f}/右{right:+.3f}" in yaw.motor_label.text())
            self.assertFalse(yaw.apply_button.isEnabled()) # 运行时不能重置参考朝向。
            self.assertFalse(yaw.target_spin.isEnabled())
            self.assertTrue(all(not b.isEnabled() for b in yaw.target_buttons))
            self.assertEqual(self.panel._board_tuning, saved)
            self.assertFalse(self.panel._tuning_dirty)
            if index < 5:
                yaw.stop_button.click()
                self.wait(lambda: not self.panel._disarming and self.panel._board_mode == 0)
        QTest.qWait(500)
        self.assertTrue(self.panel._armed) # 目标0到位后仍保持。
        seq = self.panel._motor_seq
        self.panel._handle_line(f"ANGLE {seq} 1 0 1000")
        self.assertIn("已转 +10.00 / 剩余 -10.00", yaw.angle_label.text())
        self.assertTrue(self.panel._armed)
        self.panel._angle_stamp = time.monotonic() - 1
        self.panel._refresh_controls()
        self.assertIn("数据过期", yaw.angle_label.text())
        self.assertNotIn("+10.00", yaw.angle_label.text())
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertFalse(self.panel.speed_test_button.isEnabled())
        self.assertTrue(all(not b.isEnabled() for b in self.panel.direction_buttons.values()))
        yaw.close()
        self.wait(lambda: not self.panel._armed and not self.panel._disarming and self.panel._board_mode == 0)
        self.assertEqual(self.panel._board_tuning, saved)
        self.assertIn("PWM清零", yaw.status_label.text())

    def test_angle_zero_rate_kp_never_starts(self):
        self.dialog.close(); self.panel.yaw_test_button.click()
        yaw = self.panel.yaw_test_dialog
        yaw.kp_spin.setValue(0); yaw.apply_button.click()
        QTest.qWait(100)
        self.assertFalse(self.panel._armed)
        self.assertIn("KP大于0", yaw.status_label.text())

    def test_yaw_disconnect_requires_restart_and_space_stops(self):
        self.dialog.close(); self.panel.yaw_test_button.click()
        yaw = self.panel.yaw_test_dialog
        yaw.kp_spin.setValue(3); yaw.target_spin.setValue(20)
        yaw.apply_button.click()
        self.wait(lambda: self.panel._armed and self.panel._board_mode == 4)
        QTest.qWait(500)
        self.assertTrue(self.panel._armed)
        self.panel.connect_button.click()
        self.assertFalse(self.panel._active_yaw_test)
        self.panel.connect_button.click()
        self.wait(lambda: self.panel._tuning_known and self.panel._board_mode == 0)
        self.assertFalse(self.panel._armed)
        yaw.apply_button.click()
        self.wait(lambda: self.panel._armed and self.panel._board_mode == 4)
        QTest.keyClick(yaw, Qt.Key_Space)
        self.wait(lambda: not self.panel._armed and not self.panel._disarming)
        self.assertFalse(self.panel._active_yaw_test)

    def test_yaw_old_board_disables_start(self):
        self.panel._service = "CONTROL_AUTO_SPEED_GS_TEST"
        self.panel.yaw_test_button.click()
        self.assertFalse(self.panel.yaw_test_dialog.apply_button.isEnabled())
        self.assertIn("不支持", self.panel.yaw_test_dialog.status_label.text())
        self.assertIn("板端版本不支持", self.panel.yaw_label.text())


if __name__ == "__main__": unittest.main()
