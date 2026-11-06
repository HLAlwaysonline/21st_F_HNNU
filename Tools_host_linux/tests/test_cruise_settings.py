"""分段转向参数的自动保存、离线草稿、重连与真实C++落盘检查。"""
import json
import os
import select
import subprocess
import tempfile
import time
import unittest
import sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from teleop_panel import TeleopPanel
from Tools_host_linux.tests.test_teleop_panel import FakeBoard


class CruiseSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.storage.cleanup)
        self.path = Path(self.storage.name)/"host.json"
        self.board = FakeBoard()
        self.board.banner = b"VH2 READY 5000 300 CONTROL_AUTO_SPEED_GS_CHECK\n"
        self.window = QWidget(); layout = QVBoxLayout(self.window)
        self.panel = TeleopPanel(self.window, lambda: True, self.path)
        layout.addWidget(self.panel)
        self.panel.host_edit.setText("127.0.0.1"); self.panel.port_spin.setValue(self.board.server.serverPort())
        self.panel.mode_combo.setCurrentIndex(1)
        self.window.show(); self.window.activateWindow(); self.panel.setFocus()
        QTest.qWait(20)

    def tearDown(self):
        self.panel.shutdown(); self.board.close(); self.window.close(); QTest.qWait(10)

    def wait(self, predicate):
        end = time.monotonic()+3
        while not predicate() and time.monotonic()<end: QTest.qWait(5)
        self.assertTrue(predicate(),self.panel.tuning_label.text()+self.panel.status_label.text())

    def connect(self):
        self.panel.connect_button.click()
        self.wait(lambda:self.panel._tuning_known and self.panel._board_mode is not None)

    def test_auto_save_confirm_and_host_restart(self):
        self.connect()
        self.panel.vision_gain_spin.setValue(20)
        self.panel.turn_kp_high_spin.setValue(20)
        self.panel.turn_e1_spin.setValue(8)
        self.panel.turn_e2_spin.setValue(25)
        self.panel.speed_kp_spin.setValue(2500)
        self.wait(lambda:self.board.tuning_saves==1 and not self.panel._tuning_dirty)
        self.assertEqual(self.board.tuning[9:12],(2000,800,2500))
        self.assertEqual(self.board.tuning[6],2500)
        self.assertEqual(self.board.tuning[12],2000)
        self.assertFalse(any(s.startswith("ARM") for s in self.board.lines))
        replacement=TeleopPanel(self.window,lambda:True,self.path)
        self.assertEqual(replacement._tuning_values(),self.panel._tuning_values())
        self.assertFalse(replacement._armed)
        replacement.shutdown()

    def test_vision_gain_limits_and_old_cache_migration(self):
        self.assertEqual(self.panel.vision_gain_spin.value(), 2)
        self.panel.vision_gain_spin.setValue(21)
        self.assertEqual(self.panel.vision_gain_spin.value(), 20)
        values = list(self.panel._tuning_values())
        for invalid in (0, -1, 2001):
            values[12] = invalid
            self.assertFalse(self.panel._valid_tuning(values))
        old = list(self.board.tuning[:12])
        extra = self.panel.gears.extra
        self.path.write_text(json.dumps(dict(version=1, values=old, gears={"1": old + extra}, selected_gear=1)))
        replacement = TeleopPanel(self.window, lambda: True, self.path)
        self.assertEqual(replacement.vision_gain_spin.value(), 2)
        self.assertEqual(replacement.gears.cached["1"], old + [200] + extra)
        replacement.shutdown()

    def test_old_board_protocol_is_rejected(self):
        self.panel._receive_tuning("TUNING 1 " + " ".join(map(str, self.board.tuning[:12])))
        self.assertFalse(self.panel._tuning_known)
        self.assertIn("配套更新", self.panel.status_label.text())

    def test_persist_failure_is_not_success_and_can_retry(self):
        self.connect();self.board.save_error="persist"
        old=self.board.tuning
        self.panel.turn_kp_high_spin.setValue(15)
        self.wait(lambda:self.panel._save_failed)
        self.assertEqual(self.board.tuning,old)
        self.assertTrue(self.panel._tuning_dirty)
        self.assertTrue(self.panel.cruise_start_button.isEnabled())  # 启动按钮可重试同步，但不能使用未确认值行驶。
        self.assertIn("失败",self.panel.tuning_label.text())
        self.assertTrue(json.loads(self.path.read_text())["pending"])
        self.panel.cruise_start_button.click()
        self.wait(lambda:self.panel._save_failed and not self.panel._cruise_after_sync)
        self.assertFalse(any(s.startswith("ARM") for s in self.board.lines))
        self.board.save_error=None;self.panel.tuning_save_button.click()
        self.wait(lambda:not self.panel._tuning_dirty)

    def test_invalid_threshold_does_not_write_board(self):
        self.connect();self.panel.turn_e1_spin.setValue(30)
        QTest.qWait(650)
        self.assertFalse(any(s.startswith("SET_TUNING") for s in self.board.lines))
        self.assertFalse(self.panel.cruise_start_button.isEnabled())
        self.assertIn("非法",self.panel.tuning_label.text())

    def test_reconnect_reads_board_and_does_not_stop_running_cruise(self):
        self.board.tuning=(500,600,400,1500,1200,2,2400,3600,0,1800,600,2400,200)
        self.board.motor_mode=2;self.board.target_mmps=500
        self.connect()
        self.assertEqual(self.panel._tuning_values(),self.board.tuning)
        self.assertFalse(any(s.startswith(("ARM","SET_TUNING","DISARM")) for s in self.board.lines))
        self.assertTrue(self.panel._armed)

    def test_offline_draft_survives_and_waits_until_running_car_stops(self):
        self.panel.turn_kp_high_spin.setValue(18)
        self.panel.cruise_speed_spin.setValue(0.45)
        self.assertTrue(json.loads(self.path.read_text())["pending"])
        self.board.motor_mode=2;self.connect();QTest.qWait(650)
        self.assertEqual(self.board.tuning_saves,0)
        self.panel.stop_button.click()
        self.wait(lambda:self.board.tuning_saves==1 and not self.panel._tuning_dirty)
        self.assertEqual(self.board.tuning[0],450)
        self.assertEqual(self.board.tuning[9],1800)


@unittest.skipUnless(os.environ.get("CRUISE_SETTINGS_SERVER"),"先构建cruise_settings_test")
class RealSettingsServerTests(unittest.TestCase):
    def test_qt_to_cpp_save_and_process_restart(self):
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as directory:
            host_path=Path(directory)/"host.json"
            expected=None
            for restart in range(2):
                process=subprocess.Popen([os.environ["CRUISE_SETTINGS_SERVER"],"--serve",str(Path(directory)/"board")],
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                window=QWidget();layout=QVBoxLayout(window)
                panel=TeleopPanel(window,lambda:True,host_path);layout.addWidget(panel)
                try:
                    self.assertTrue(select.select([process.stdout],[],[],3)[0])
                    line=process.stdout.readline();self.assertTrue(line.startswith("LISTEN "),line)
                    panel.host_edit.setText("127.0.0.1");panel.port_spin.setValue(int(line.split()[1]))
                    panel.mode_combo.setCurrentIndex(1);window.show();window.activateWindow();panel.setFocus()
                    QTest.qWait(20);panel.connect_button.click()
                    def wait(predicate):
                        end=time.monotonic()+3
                        while not predicate() and time.monotonic()<end:QTest.qWait(5)
                        self.assertTrue(predicate(),panel.tuning_label.text()+panel.status_label.text())
                    wait(lambda:panel._tuning_known and panel._board_mode==0)
                    if restart==0:
                        panel.vision_gain_spin.setValue(7.25)
                        panel.turn_kp_high_spin.setValue(17)
                        panel.turn_e1_spin.setValue(7);panel.turn_e2_spin.setValue(23)
                        panel.cruise_speed_spin.setValue(0.55)
                        wait(lambda:not panel._tuning_dirty)
                        expected=panel._tuning_values()
                    else:self.assertEqual(panel._tuning_values(),expected)
                    self.assertFalse(panel._armed)
                    panel.cruise_start_button.click();wait(lambda:panel._armed)
                    self.assertIn("PWM=0",panel.cruise_note.text())
                    panel.stop_button.click();wait(lambda:not panel._disarming and not panel._armed)
                finally:
                    panel.shutdown();window.close();process.terminate()
                    output,errors=process.communicate(timeout=3)
                    self.assertEqual(process.returncode,0,errors+output)
                    app.processEvents()
