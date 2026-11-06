"""Qt连接真实C++档位服务，验证完整快照、扩档、重启与车机改动冲突。"""
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from teleop_panel import TeleopPanel


@unittest.skipUnless(os.environ.get("CRUISE_GEARS_SERVER"), "需要无硬件C++档位服务")
class CruiseGearsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        qInstallMessageHandler(lambda *_args: None)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.window = QWidget()
        QVBoxLayout(self.window)
        self.panel = TeleopPanel(self.window, lambda: True, self.root / "host.json")
        self.window.layout().addWidget(self.panel)
        self.panel.mode_combo.setCurrentIndex(1)
        self.window.show()
        self.start_server()
        self.connect()

    def tearDown(self):
        self.panel.shutdown()
        self.stop_server()
        self.window.close()
        QTest.qWait(10)
        self.directory.cleanup()

    def start_server(self):
        self.server = subprocess.Popen([os.environ["CRUISE_GEARS_SERVER"], "--serve", str(self.root)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertTrue(select.select([self.server.stdout], [], [], 4)[0])
        line = self.server.stdout.readline()
        self.assertTrue(line.startswith("LISTEN "), line)
        self.port = int(line.split()[1])

    def stop_server(self):
        if self.server.poll() is None:
            self.server.terminate()
        out, error = self.server.communicate(timeout=4)
        self.assertEqual(self.server.returncode, 0, out + error)

    def wait(self, predicate):
        end = time.monotonic() + 5
        while not predicate() and time.monotonic() < end:
            QTest.qWait(10)
        self.assertTrue(predicate(), self.panel.gears.label.text() + self.panel.status_label.text())

    def connect(self):
        self.panel.host_edit.setText("127.0.0.1")
        self.panel.port_spin.setValue(self.port)
        self.panel.connect_button.click()
        self.wait(lambda: self.panel.gears.revision and self.panel._board_mode == 0 and not self.panel.gears.pending)

    def request(self, kind):
        self.wait(lambda: self.panel.gears.editable())
        self.panel.gears.request(kind)
        self.wait(lambda: not self.panel.gears.pending)

    def test_full_profile_add_select_and_restart(self):
        p = self.panel
        self.assertEqual(p.gear_combo.count(), 5)
        self.assertTrue(p.cruise_start_button.isEnabled())  # 未标定档不限制合法参数启动。
        p.vision_gain_spin.setValue(20)
        p.power_spin.setValue(1400)
        p.cruise_speed_spin.setValue(.42)
        p.cruise_pressure_check.setChecked(True)
        p.cruise_pressure_duty_spin.setValue(6.5)
        p.esc_test_dialog.duty_spin.setValue(7)
        p.open_speed_test()
        p.speed_test_dialog.target_spin.setValue(.2)
        p.speed_test_dialog.pid_spins[0].setValue(2400)
        p.open_yaw_test()
        p.yaw_test_dialog.target_spin.setValue(-45)
        p.yaw_test_dialog.angle_kp_spin.setValue(1.2)
        p.yaw_test_dialog.rate_limit_spin.setValue(30)
        self.wait(lambda: not p._tuning_dirty and not p.gears.pending)
        expected = p.gears.capture()
        self.request("save")
        self.assertEqual(p.gears.values, expected)
        self.assertTrue(p.gears.matches)
        p._receive_esc("ESC_PWM 50 500 1000 600 1 650")
        self.assertEqual(p.esc_test_dialog.duty_spin.value(), 7)  # 巡航负压反馈不覆盖独立测试设定。
        p._receive_esc("ESC_PWM 50 500 1000 600 0 500")
        cached = json.loads((self.root / "host.json").read_text())
        self.assertEqual(cached["gears"]["1"], list(expected))
        self.assertFalse(p._armed)
        self.request("add")
        self.assertEqual(p.gear_combo.count(), 6)
        p.gear_combo.setCurrentIndex(5)
        self.request("select")
        self.assertEqual(p.gears.selected, 6)
        self.assertFalse(p.gears.matches)
        # 各字段均与1档不同，检查核心、负压、手动和两个测试窗口一起恢复。
        second = (560, 400, 400, 4500, 4400, 25, 2500, 4500, 2, 500, 600, 2100, 725,
                  1800, 0, 750, 350, 2600, 4600, 4, 9000, 450, 6, 150, 4000, 800)
        p.gears.apply(second)
        expected_six = p.gears.capture()
        self.assertEqual(expected_six, second)
        self.request("save")
        p.gear_combo.setCurrentIndex(0)
        self.request("select")
        self.assertEqual(p.gears.capture(), expected)  # 已标定档完整恢复所有26项设定。
        self.assertFalse(p._armed or p._arming)
        p.gear_combo.setCurrentIndex(5)
        self.request("select")
        self.assertEqual(p.gears.capture(), expected_six)
        # 即使板端参数未变，重新选择当前档也必须清除电脑未保存修改。
        p.power_spin.setValue(1999)
        self.request("select")
        self.assertEqual(p.gears.capture(), expected_six)
        p.open_yaw_test(); p.open_speed_test()
        self.assertEqual(p.gears.capture(), expected_six)  # 再次打开不覆盖已存测试参数。
        p._drop_connection("test restart")
        self.stop_server()
        self.start_server()
        self.connect()
        self.assertEqual(p.gears.selected, 6)
        self.assertEqual(p.gears.capture(), expected_six)
        self.assertFalse(p._armed)
        replacement = TeleopPanel(self.window, lambda: True, self.root / "host.json")
        try:
            replacement.open_speed_test(); replacement.open_yaw_test()
            self.assertEqual(replacement.gears.selected, 6)
            self.assertEqual(replacement.gear_combo.currentIndex(), 5)
            self.assertEqual(replacement.gear_combo.count(), 6)
            self.assertEqual(replacement.gears.capture(), expected_six)
            self.assertFalse(replacement._armed)
        finally:
            replacement.shutdown()

    def test_screen_change_and_stale_draft(self):
        p = self.panel
        self.request("save")
        before = (self.root / "host.json").stat().st_mtime_ns
        QTest.qWait(1200)
        self.assertEqual((self.root / "host.json").stat().st_mtime_ns, before)  # 无变化轮询不写盘。
        revision = p.gears.revision
        os.kill(self.server.pid, signal.SIGUSR1)
        self.wait(lambda: p.gears.revision > revision and not p.gears.pending)
        self.assertEqual(p.cruise_speed_spin.value(), .75)
        self.assertEqual(p.power_spin.value(), 777)
        self.assertTrue(p.gears.matches)
        # 留下仅电脑修改的手动PWM草稿，车机保存不能静默覆盖它。
        p.power_spin.setValue(999)
        self.assertTrue(p.cruise_start_button.isEnabled())
        revision = p.gears.revision
        os.kill(self.server.pid, signal.SIGUSR1)
        self.wait(lambda: p.gears.revision > revision and not p.gears.pending)
        self.assertEqual(p.power_spin.value(), 999)
        self.assertIn("草稿", p.gears.label.text())
        self.assertTrue(p._save_failed)
        self.request("save")
        self.assertEqual(p.gears.values[13], 999)
        self.assertTrue(p.gears.matches)

    def test_select_preserves_unsynced_draft_then_start_without_saving(self):
        p = self.panel
        self.request("save")
        saved = p.gears.capture()
        p.cruise_speed_spin.setValue(.56)
        p.power_spin.setValue(1900)
        p.cruise_pressure_duty_spin.setValue(7.5)
        p.gear_combo.setCurrentIndex(1)
        self.request("select")
        self.assertEqual(p.cruise_speed_spin.value(), .56)
        self.assertEqual(p.power_spin.value(), 1900)
        self.assertEqual(p.cruise_pressure_duty_spin.value(), 7.5)
        self.assertTrue(p._tuning_dirty)
        self.assertFalse(p.gears.flags[1])
        self.assertEqual(p.gears.cached["1"], list(saved))
        p.cruise_start_button.click()
        self.wait(lambda: p._armed)
        self.assertEqual(p._requested_tuning[0], 560)
        self.assertEqual(p._board_tuning[0], 560)
        self.assertFalse(p.gears.flags[1])
        self.assertFalse(p.gears.matches)
        self.assertEqual(p.gears.cached["1"], list(saved))
        p.disarm("test")
        self.wait(lambda: not p._disarming and p._board_mode == 0)
        self.request("save")
        self.assertTrue(p.gears.flags[1])
        self.assertEqual(p.gears.values[0], 560)
        self.assertEqual(p.gears.values[13], 1900)

    def test_invalid_parameters_and_cancel_pending_start(self):
        p = self.panel
        p.turn_e1_spin.setValue(30)
        p.turn_e2_spin.setValue(20)
        self.assertFalse(p.cruise_start_button.isEnabled())
        p._toggle_arm(True)
        self.assertFalse(p._arming or p._cruise_after_sync)
        p.turn_e2_spin.setValue(40)
        p.cruise_start_button.click()
        self.assertTrue(p._cruise_after_sync)
        p.cruise_start_button.click()
        QTest.qWait(700)
        self.assertFalse(p._armed or p._arming or p._cruise_after_sync)

    def test_unsaved_start_with_valid_current_parameters(self):
        p = self.panel
        self.assertFalse(any(p.gears.flags))
        p.cruise_start_button.click()
        self.wait(lambda: p._armed)
        self.assertFalse(any(p.gears.flags))

    def test_stale_write_refused_and_connection_kept(self):
        p = self.panel
        self.request("save")
        revision = p.gears.revision
        p.gears.query_at = time.monotonic() + 10  # 暂停查询以制造旧版本写入。
        os.kill(self.server.pid, signal.SIGUSR1)
        QTest.qWait(80)
        p.gears.request("save")
        self.wait(lambda: p.gears.revision > revision and not p.gears.pending)
        self.assertIn("未覆盖", p.gears.label.text())
        self.assertTrue(p._ready)
        self.assertTrue(p._save_failed)


if __name__ == "__main__":
    unittest.main()
