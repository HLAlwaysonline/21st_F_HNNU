"""可选端到端检查：Qt按钮 → 原生C++ TCP/巡航控制 → 模拟PWM。"""
import os
import select
import subprocess
import sys
import time
import unittest
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from teleop_panel import TeleopPanel


@unittest.skipUnless(os.environ.get("CRUISE_TEST_SERVER"), "先构建原生cruise_speed_remote_test并设置CRUISE_TEST_SERVER")
class CruiseRealServerTests(unittest.TestCase):
    def test_start_stop_against_real_cpp_controller(self):
        app = QApplication.instance() or QApplication([])
        process = subprocess.Popen([os.environ["CRUISE_TEST_SERVER"], "--serve", "0"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        window = QWidget()
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        panel = TeleopPanel(window, lambda: True, Path(storage.name)/"cruise.json")
        try:
            self.assertTrue(select.select([process.stdout], [], [], 3)[0], "C++检查端未就绪")
            line = process.stdout.readline().strip()
            self.assertTrue(line.startswith("LISTEN "), line)
            layout = QVBoxLayout(window); layout.addWidget(panel)
            panel.host_edit.setText("127.0.0.1")
            panel.port_spin.setValue(int(line.split()[1]))
            panel.mode_combo.setCurrentIndex(1)
            panel.cruise_speed_spin.setValue(1.500)
            panel.turn_speed_spin.setValue(0.400)
            panel.turn_kp_spin.setValue(-150)
            panel.turn_kd_spin.setValue(0.05)
            panel.left_limit_spin.setValue(1800)
            panel.right_limit_spin.setValue(900)
            window.show(); window.activateWindow(); panel.setFocus()
            QTest.qWait(20)
            panel.connect_button.click()
            def wait(predicate):
                end = time.monotonic() + 2
                while not predicate() and time.monotonic() < end: QTest.qWait(5)
                self.assertTrue(predicate(), panel.status_label.text())
            wait(panel.cruise_start_button.isEnabled)
            panel.cruise_start_button.click()
            wait(lambda: panel._armed)
            self.assertIn("PWM=0", panel.cruise_note.text())
            self.assertIn("目标1.500m/s", panel.cruise_note.text())
            self.assertIn("转向速度差±0.400m/s", panel.cruise_note.text())
            self.assertIn("KP-150", panel.cruise_note.text())
            self.assertIn("KD0.05", panel.cruise_note.text())
            QTest.qWait(450)  # 超过300ms板端看门狗，不发送巡航心跳，仍由板端持续闭环。
            self.assertEqual(panel.cruise_start_button.text(), "停止巡航")
            self.assertIn("目标左+1.500/右+1.500", panel.motor_label.text())
            self.assertIn("实测左+0.000/右+0.000", panel.motor_label.text())
            self.assertFalse(panel.arm_button.isEnabled())
            panel.stop_button.click()
            wait(lambda: panel.cruise_start_button.text() == "启动巡航" and
                           panel.cruise_start_button.isEnabled())
            QTest.qWait(100)
            self.assertEqual(panel.cruise_start_button.text(), "启动巡航")
            panel.mode_combo.setCurrentIndex(0)
            wait(panel.arm_button.isEnabled)
            panel.arm_button.click()
            wait(lambda: panel._armed)
            panel.direction_buttons["D"].pressed.emit()
            QTest.qWait(150)
            self.assertIn("手动", panel.motor_label.text())
            self.assertIn("左 +0 / 右 +0", panel.motor_label.text())
            panel.direction_buttons["D"].released.emit()
            panel.stop_button.click()
            wait(lambda: not panel._disarming)
        finally:
            panel.shutdown(); window.close()
            process.terminate()
            output, errors = process.communicate(timeout=3)
            self.assertEqual(process.returncode, 0, errors)
            self.assertNotIn("OUTPUT ", output, "只联调模式发生了非零PWM")
            self.assertIn("SPEED_APPLIED 1500 400 -15000 1800 900 50 2000 4000 0", output, "目标车速/转向PD/速度PID/限幅未送达真实C++控制门控")
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
