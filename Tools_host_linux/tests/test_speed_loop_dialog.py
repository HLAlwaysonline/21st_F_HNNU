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


if __name__ == "__main__": unittest.main()
