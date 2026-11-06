"""Qt loopback tests; no board or motor hardware is contacted."""

import os
import sys
import time
import unittest
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QEvent, QPoint, QPointF, QTimer, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtNetwork import QAbstractSocket, QHostAddress, QTcpServer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit, QVBoxLayout, QWidget

from teleop_panel import TeleopPanel, wheel_pwm


class FakeBoard:
    def __init__(self):
        self.server = QTcpServer()
        if not self.server.listen(QHostAddress.LocalHost, 0):
            raise RuntimeError(self.server.errorString())
        self.server.newConnection.connect(self.accept)
        self.client = None
        self.lines = []
        self.buffer = bytearray()
        self.send_acks = self.send_arm = self.send_disarm = True
        self.send_motor = True
        self.motor_left = self.motor_right = self.motor_mode = 0
        self.left_limit = self.right_limit = 2500
        self.target_mmps = 0
        self.tuning = (300,300,300,5000,5000,0,2000,4000,0,300,500,2000,200)
        self.save_error = None
        self.tuning_saves = 0
        self.banner = b"VH2 READY 1600 300\n"
        self.esc_duty = 500
        self.esc_limits = (500, 1000)
        self.esc_start = 600
        self.esc_enabled = False
        self.esc_error = None
        self.reply_esc = True
        self.cruise_reply = ""
        self.cruise_started_at = 0.0
        self.cruise_timer = QTimer(self.server)
        self.cruise_timer.setSingleShot(True)
        self.cruise_timer.setTimerType(Qt.PreciseTimer)
        self.cruise_timer.timeout.connect(self.finish_cruise)

    def start_cruise(self, reply):
        self.cruise_reply = reply
        if self.esc_enabled and b" ESC_LEAD" in self.banner:
            self.send("CRUISE_WAIT_PRESSURE 1000\n")
            self.cruise_timer.start(1000)
        else:
            self.finish_cruise()

    def finish_cruise(self):
        if self.cruise_reply:
            reply, self.cruise_reply = self.cruise_reply, ""
            self.cruise_started_at = time.monotonic()
            self.send(reply)

    def accept(self):
        self.client = self.server.nextPendingConnection()
        self.client.readyRead.connect(self.read)
        self.client.write(self.banner)
        if b" ESC" in self.banner:
            self.send_esc()

    def send_esc(self):
        self.send(f"ESC_PWM 50 {self.esc_limits[0]} {self.esc_limits[1]} {self.esc_start} "
                  f"{int(self.esc_enabled)} {self.esc_duty}\n")

    def send(self, text):
        for response in text.splitlines():
            if response.startswith("SPEED_ARMED "):
                fields = list(map(int, response.split()[1:]))
                self.left_limit, self.right_limit = fields[3:5]
                self.target_mmps = fields[0]
                self.motor_mode = 2
            elif response.startswith("SCHEDULE_ARMED 2 "):
                fields = list(map(int, response.split()[2:]))
                self.left_limit, self.right_limit = fields[3:5]
                self.target_mmps = fields[0]
                self.motor_mode = 2
            elif response == "DISARMED" or response.startswith("STOPPED "):
                self.motor_mode = self.motor_left = self.motor_right = 0
        self.client.write(text.encode("ascii"))
        self.client.flush()

    def read(self):
        self.buffer.extend(bytes(self.client.readAll()))
        while b"\n" in self.buffer:
            raw, _, tail = self.buffer.partition(b"\n")
            self.buffer = bytearray(tail)
            line = raw.decode("ascii")
            self.lines.append(line)
            if line == "GET_ESC":
                self.send_esc()
            elif line.startswith("SET_ESC "):
                if self.esc_error:
                    self.send("ESC_ERROR " + self.esc_error + "\n")
                    continue
                _, enabled, duty = line.split()
                self.esc_enabled = enabled == "1"
                self.esc_duty = int(duty) if self.esc_enabled else 500
                if self.reply_esc:
                    self.send_esc()
                if not self.esc_enabled and self.cruise_reply:
                    self.cruise_timer.stop(); self.cruise_reply = ""
                    self.send("STOPPED pressure\n")
            elif line == "GET_TUNING":
                self.send("TUNING 2 " + " ".join(map(str,self.tuning)) + "\n")
            elif line.startswith("SET_TUNING "):
                if self.save_error:
                    self.send("TUNING_ERROR " + self.save_error + "\n")
                else:
                    self.tuning = tuple(map(int,line.split()[1:]))
                    self.tuning_saves += 1
                    self.send("TUNING_SAVED 2 " + " ".join(map(str,self.tuning)) + "\n")
            elif line == "ARM_SAVED":
                self.start_cruise("SCHEDULE_ARMED 2 " + " ".join(map(str,self.tuning)) + "\n")
            elif line == "ARM" and self.send_arm:
                self.send("ARMED\n")
            elif line.startswith("ARM_SPEED ") and self.send_arm:
                self.start_cruise("SPEED_ARMED " + " ".join(line.split()[1:]) + "\n")
            elif line.startswith("ARM_MANUAL ") and self.send_arm:
                self.left_limit, self.right_limit = map(int, line.split()[1:])
                self.motor_mode = 1
                self.send("MANUAL_ARMED " + " ".join(line.split()[1:]) + "\n")
            elif line.startswith("ARM "):
                self.send("ERROR syntax\n")
            elif line == "BRAKE":
                self.motor_mode = 5
                self.send("STOPPING\n")
            elif line == "DISARM" and self.send_disarm:
                self.cruise_timer.stop(); self.cruise_reply = ""
                self.motor_mode = self.motor_left = self.motor_right = 0
                if b" ESC" in self.banner:
                    self.esc_duty = 500
                    self.esc_enabled = False
                    self.send_esc()
                self.send("DISARMED\n")
            elif line.startswith("DRIVE ") and self.send_acks:
                _, _, left, right = line.split()
                self.motor_left = max(-self.left_limit, min(self.left_limit, int(left)))
                self.motor_right = max(-self.right_limit, min(self.right_limit, int(right)))
                self.send("ACK " + line.split()[1] + "\n")
            elif line.startswith("CRUISE ") and self.send_acks:
                self.send("ACK " + line.split()[1] + "\n")
            elif line.startswith("GET_MOTOR ") and self.send_motor:
                seq = line.split()[1]
                powered = b"CHECK" not in self.banner
                cap = int(self.banner.split()[2])
                left, right = (self.motor_left, self.motor_right) if powered else (0, 0)
                self.send(f"MOTOR {seq} {left} {right} {min(self.left_limit, cap)} {min(self.right_limit, cap)} "
                          f"{self.motor_mode} {int(powered)} 0 {self.target_mmps if self.motor_mode == 2 else 0} "
                          f"{self.target_mmps if self.motor_mode == 2 else 0} 0 0\n")

    def commands(self):
        return [line for line in self.lines if not line.startswith("GET_MOTOR ")]

    def drives(self):
        return [tuple(map(int, line.split()[1:])) for line in self.lines if line.startswith("DRIVE ")]

    def close(self):
        self.cruise_timer.stop(); self.cruise_reply = ""
        if self.client:
            self.client.abort()
        self.server.close()


class TeleopPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.storage.cleanup)
        self.board = FakeBoard()
        self.video_ok = True
        self.window = QWidget()
        layout = QVBoxLayout(self.window)
        self.editor = QLineEdit()
        layout.addWidget(self.editor)
        self.panel = TeleopPanel(self.window, lambda: self.video_ok, Path(self.storage.name)/"cruise.json")
        layout.addWidget(self.panel)
        self.panel.host_edit.setText("127.0.0.1")
        self.panel.port_spin.setValue(self.board.server.serverPort())
        self.window.show()
        self.window.activateWindow()
        self.panel.setFocus()
        QTest.qWait(15)

    def tearDown(self):
        self.panel.shutdown()
        self.board.close()
        self.window.close()
        self.window.deleteLater()
        QTest.qWait(5)

    def wait_for(self, predicate, timeout=700):
        end = time.monotonic() + timeout / 1000
        while not predicate() and time.monotonic() < end:
            QTest.qWait(5)
        self.assertTrue(predicate(), self.panel.status_label.text())

    def connect(self):
        self.panel.connect_button.click()
        self.wait_for(lambda: self.panel._ready)

    def arm(self):
        if not self.panel._ready:
            self.connect()
        before = len(self.board.drives())
        self.panel.arm_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.wait_for(lambda: len(self.board.drives()) > before)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def press(self, key):
        QTest.keyPress(self.panel, key)
        QTest.qWait(12)

    def release(self, key):
        QTest.keyRelease(self.panel, key)
        QTest.qWait(12)

    def test_cruise_ui_has_five_uncalibrated_gears_and_cannot_arm(self):
        self.assertEqual(self.panel.mode_combo.currentText(), "手动遥控")
        self.assertFalse(self.panel.cruise_controls.isVisible())
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.assertTrue(self.panel.cruise_controls.isVisible())
        self.assertEqual(self.panel.gear_combo.count(), 5)
        for gear in range(5):
            self.assertIn(f"{gear + 1} 档", self.panel.gear_combo.itemText(gear))
            self.assertIn("待标定", self.panel.gear_combo.itemText(gear))
            self.panel.gear_combo.setCurrentIndex(gear)
            self.assertFalse(self.panel.cruise_start_button.isEnabled())
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertFalse(self.panel.power_spin.isEnabled())
        self.assertTrue(self.panel.stop_button.isEnabled())
        self.panel.cruise_start_button.click()
        self.panel._toggle_arm()  # 直接调用也不能绕过界面禁用。
        self.panel._mouse_direction("W", True)
        self.press(Qt.Key_W)
        self.release(Qt.Key_W)
        QTest.qWait(80)
        self.assertFalse(self.panel._armed)
        self.assertFalse(self.board.lines)
        self.panel.connect_button.click()
        self.connect()
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertFalse(self.panel.cruise_start_button.isEnabled())
        self.assertFalse(self.board.lines)

    def test_speed_pid_gains_echo_and_edit_disarms(self):
        self.board.banner = b"VH2 READY 4000 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.speed_kp_spin.setValue(2500)
        self.panel.speed_ki_spin.setValue(6000)
        self.panel.speed_kd_spin.setValue(10)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 300 300 300 4000 4000 0 2500 6000 10", self.board.lines)
        self.panel.speed_ki_spin.setValue(4000)
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        self.assertFalse(self.panel._armed)

    def test_cruise_5000_limits_and_request(self):
        self.board.banner = b"VH2 READY 5000 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.assertEqual(self.panel.power_spin.maximum(), 5000)
        self.assertEqual(self.panel.left_limit_spin.value(), 5000)
        self.assertEqual(self.panel.right_limit_spin.value(), 5000)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 300 300 300 5000 5000 0 2000 4000 0", self.board.lines)

    def test_cruise_4000_limits_and_request(self):
        self.board.banner = b"VH2 READY 4000 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.assertEqual(self.panel.left_limit_spin.value(), 4000)
        self.assertEqual(self.panel.right_limit_spin.value(), 4000)
        self.assertEqual(self.panel.cruise_speed_spin.value(), 0.3)
        self.panel.cruise_speed_spin.setValue(4.0)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 4000 300 300 4000 4000 0 2000 4000 0", self.board.lines)

    def test_cruise_start_requires_confirmation_and_stop_ends_heartbeats(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.assertTrue(self.panel.cruise_start_button.isEnabled())
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertIn("目标0.300m/s", self.panel.cruise_note.text())
        self.assertIn("m/s", self.panel.cruise_note.text())
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.wait_for(lambda: self.panel._armed)
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))
        self.assertIn("ARM_SPEED 300 300 300 2500 2500 0 2000 4000 0", self.board.lines)
        self.assertFalse(self.board.drives())
        self.assertIn("PWM=0", self.panel.cruise_note.text())
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        count = len(self.board.commands())
        QTest.qWait(100)
        self.assertEqual(len(self.board.commands()), count)
        self.assertFalse(self.panel._armed)

    def test_custom_cruise_pwm_requires_board_echo_before_heartbeat(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.cruise_speed_spin.setValue(1.5)
        self.panel.turn_speed_spin.setValue(0.4)
        self.panel.turn_kp_spin.setValue(6.5)
        self.panel.turn_kd_spin.setValue(0.05)
        self.board.send_arm = False
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "ARM_SPEED 1500 400 650 2500 2500 50 2000 4000 0" in self.board.lines)
        self.assertFalse(self.panel.cruise_speed_spin.isEnabled())
        self.assertFalse(self.panel.turn_speed_spin.isEnabled())
        self.assertFalse(self.panel.turn_kp_spin.isEnabled())
        self.assertFalse(self.panel.turn_kd_spin.isEnabled())
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))
        self.board.send("SPEED_ARMED 1500 400 650 2500 2500 50 2000 4000 0\n")
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("目标1.500m/s", self.panel.cruise_note.text())
        self.assertIn("转向速度差±0.400m/s", self.panel.cruise_note.text())
        self.assertIn("KP6.5", self.panel.cruise_note.text())
        self.assertIn("KD0.05", self.panel.cruise_note.text())
        self.panel.stop_button.click()
        self.wait_for(lambda: not self.panel._disarming)
        self.assertTrue(self.panel.cruise_speed_spin.isEnabled())
        self.assertTrue(self.panel.turn_speed_spin.isEnabled())
        self.assertTrue(self.panel.turn_kp_spin.isEnabled())
        self.assertTrue(self.panel.turn_kd_spin.isEnabled())

    def test_custom_cruise_wrong_echo_disconnects_without_heartbeat(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.board.send_arm = False
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "ARM_SPEED 300 300 300 2500 2500 0 2000 4000 0" in self.board.lines)
        self.board.send("SPEED_ARMED 300 200 650 2500 2500 0 2000 4000 0\n")
        self.wait_for(lambda: not self.panel._ready)
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))

    def test_combined_manual_limits_telemetry_and_explicit_switch(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.panel.left_limit_spin.setValue(1800)
        self.panel.right_limit_spin.setValue(900)
        self.panel.power_spin.setValue(2500)
        self.arm()
        self.assertIn("ARM_MANUAL 1800 900", self.board.lines)
        self.assertFalse(self.panel.left_limit_spin.isEnabled())
        self.assertFalse(self.panel.right_limit_spin.isEnabled())
        self.press(Qt.Key_D)
        self.wait_for(lambda: "左 +1800 / 右 -900" in self.panel.motor_label.text())
        self.release(Qt.Key_D)
        self.wait_for(lambda: "左 +0 / 右 +0" in self.panel.motor_label.text())
        self.panel.mode_combo.setCurrentIndex(1)
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.assertFalse(any(line.startswith("ARM_SPEED") for line in self.board.lines))
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 300 300 300 1800 900 0 2000 4000 0", self.board.lines)
        before = len(self.board.drives())
        self.press(Qt.Key_W)
        self.release(Qt.Key_W)
        self.assertEqual(len(self.board.drives()), before)
        self.panel.mode_combo.setCurrentIndex(0)
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.arm()
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_motor_data_stale_and_old_reply_does_not_refresh(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.connect()
        self.wait_for(lambda: self.panel._motor_stamp > 0)
        previous_seq = self.panel._motor_seq
        self.board.send_motor = False
        self.wait_for(lambda: "数据过期" in self.panel.motor_label.text(), timeout=1100)
        stamp = self.panel._motor_stamp
        self.board.send(f"MOTOR {previous_seq} 0 0 2500 2500 0 1 0 0 0 0 0\n")
        QTest.qWait(30)
        self.assertEqual(self.panel._motor_stamp, stamp)
        self.assertIn("数据过期", self.panel.motor_label.text())

    def test_check_motor_nonzero_reply_disconnects(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.board.send_motor = False
        self.connect()
        self.wait_for(lambda: self.panel._motor_pending > 0)
        self.board.send(f"MOTOR {self.panel._motor_seq} 1 0 2500 2500 0 0 0 0 0 0 0\n")
        self.wait_for(lambda: not self.panel._ready)
        self.assertIn("回传异常", self.panel.status_label.text())

    def test_manual_cap_echo_mismatch_cannot_enable_motion(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.board.send_arm = False
        self.panel.right_limit_spin.setValue(900)
        self.connect()
        self.panel.arm_button.click()
        self.wait_for(lambda: "ARM_MANUAL 2500 900" in self.board.lines)
        self.board.send("MANUAL_ARMED 2500 2500\n")
        self.wait_for(lambda: not self.panel._ready)
        self.assertFalse(self.board.drives())

    def test_motor_future_query_reply_cannot_refresh_display(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.board.send_motor = False
        self.connect()
        self.wait_for(lambda: self.panel._motor_pending > 0)
        self.board.send(f"MOTOR {self.panel._motor_seq + 1} 0 0 2500 2500 0 1 0 0 0 0 0\n")
        self.wait_for(lambda: not self.panel._ready)
        self.assertIn("回传异常", self.panel.status_label.text())

    def test_missing_first_motor_reply_is_not_reported_as_zero(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.board.send_motor = False
        self.connect()
        self.wait_for(lambda: "尚未收到" in self.panel.motor_label.text(), timeout=1100)
        self.assertIn("数据过期", self.panel.motor_label.text())
        self.assertNotIn("左 +0", self.panel.motor_label.text())

    def test_custom_cruise_edit_stops_and_never_rearms_itself(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.panel.turn_speed_spin.setValue(0.35)  # 模拟程序修改，禁用编辑框也不能旁路停车。
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        count = len(self.board.commands())
        QTest.qWait(100)
        self.assertEqual(len(self.board.commands()), count)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 300 350 300 2500 2500 0 2000 4000 0", self.board.lines)

    def test_old_cruise_firmware_rejected_and_custom_values_bounded(self):
        self.panel.cruise_speed_spin.setValue(9.0)
        self.panel.turn_speed_spin.setValue(9.0)
        self.assertEqual(self.panel.cruise_speed_spin.value(), 7.0)
        self.assertEqual(self.panel.turn_speed_spin.value(), 7.0)
        self.panel.turn_kp_spin.setValue(500)
        self.assertEqual(self.panel.turn_kp_spin.value(), 150.0)
        self.board.banner = b"VH2 READY 1600 300 CRUISE\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.connect_button.click()
        self.wait_for(lambda: "不支持手动/巡航切换及PWM回传" in self.panel.status_label.text())
        self.assertFalse(self.panel.cruise_start_button.isEnabled())
        self.assertFalse(self.board.lines)

    def test_previous_two_parameter_firmware_rejected(self):
        self.board.banner = b"VH2 READY 1600 300 CRUISE_PWM_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.connect_button.click()
        self.wait_for(lambda: "不支持手动/巡航切换及PWM回传" in self.panel.status_label.text())
        self.assertFalse(self.board.lines)

    def test_cruise_limits_follow_smaller_firmware_banner(self):
        self.board.banner = b"VH2 READY 1600 300 CONTROL_AUTO_SPEED\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.cruise_speed_spin.setValue(2.5)
        self.panel.turn_speed_spin.setValue(5.0)
        self.connect()
        self.assertEqual(self.panel.cruise_speed_spin.maximum(), 7.0)
        self.assertEqual(self.panel.cruise_speed_spin.value(), 2.5)
        self.assertEqual(self.panel.turn_speed_spin.maximum(), 7.0)
        self.assertIn("单轮限幅±1600", self.panel.cruise_note.text())

    def test_kp_edit_stops_and_requires_new_explicit_confirmation(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.panel.turn_kp_spin.setValue(3.1)
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 300 300 310 2500 2500 0 2000 4000 0", self.board.lines)
        self.assertIn("KP3.1", self.panel.cruise_note.text())

    def test_kd_edit_requires_stop_and_new_confirmation(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.assertEqual(self.panel.turn_speed_spin.value(), 0.3)
        self.assertEqual(self.panel.turn_kd_spin.value(), 0)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.panel.turn_kd_spin.setValue(0.025)
        self.wait_for(lambda: not self.panel._disarming and not self.panel._armed)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM_SPEED 300 300 300 2500 2500 25 2000 4000 0", self.board.lines)
        self.assertIn("KD0.025", self.panel.cruise_note.text())

    def test_old_control_without_kd_is_rejected(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_CHECK\n"
        self.panel.connect_button.click()
        self.wait_for(lambda: not self.panel._ready and "KD调参" in self.panel.status_label.text())
        self.assertFalse(self.board.lines)

    def test_signed_kp_endpoints_zero_and_default_turn_limit(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.assertEqual(self.panel.turn_speed_spin.value(), 0.3)
        self.assertEqual(self.panel.turn_kp_spin.value(), 3)
        self.assertEqual(self.panel.turn_kp_spin.minimum(), -150)
        self.assertEqual(self.panel.turn_kp_spin.maximum(), 150)
        self.connect()
        for kp, token in ((-150, -15000), (0, 0), (150, 15000)):
            self.panel.turn_kp_spin.setValue(kp)
            self.panel.cruise_start_button.click()
            self.wait_for(lambda: self.panel._armed)
            self.assertIn(f"ARM_SPEED 300 300 {token} 2500 2500 0 2000 4000 0", self.board.lines)
            self.assertIn(f"KP{kp}", self.panel.cruise_note.text())
            if kp < 0:
                self.assertIn("警告", self.panel.cruise_note.text())
            self.panel.stop_button.click()
            self.wait_for(lambda: not self.panel._disarming)

    def test_negative_kp_echo_must_preserve_sign(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.board.send_arm = False
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.turn_kp_spin.setValue(-150)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "ARM_SPEED 300 300 -15000 2500 2500 0 2000 4000 0" in self.board.lines)
        self.board.send("SPEED_ARMED 300 300 15000 2500 2500 0 2000 4000 0\n")
        self.wait_for(lambda: not self.panel._ready)
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))

    def test_wrong_kd_echo_does_not_enable_cruise(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.board.send_arm = False
        self.panel.mode_combo.setCurrentIndex(1)
        self.panel.turn_kd_spin.setValue(0.05)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "ARM_SPEED 300 300 300 2500 2500 50 2000 4000 0" in self.board.lines)
        self.board.send("SPEED_ARMED 300 300 300 2500 2500 0 2000 4000 0\n")
        self.wait_for(lambda: not self.panel._ready)
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))

    def test_cruise_fault_stops_heartbeats_and_requires_explicit_restart(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("目标0.300m/s", self.panel.cruise_note.text())
        self.board.send("STOPPED vision\n")
        self.wait_for(lambda: not self.panel._armed)
        self.assertIn("视觉", self.panel.status_label.text())
        count = len(self.board.commands())
        QTest.qWait(120)
        self.assertEqual(len(self.board.commands()), count)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.panel.mode_combo.setCurrentIndex(0)
        self.wait_for(lambda: not self.panel._disarming)
        self.assertTrue(self.panel.arm_button.isEnabled())
        self.assertFalse(self.board.drives())

    def test_cruise_stop_reason_survives_motor_polling(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        for reason, detail in (("control_not_ready", "控制尚未就绪"), ("period", "控制周期超限"),
                               ("vision", "视觉无效或过期")):
            with self.subTest(reason=reason):
                self.panel.cruise_start_button.click()
                self.wait_for(lambda: self.panel._armed)
                self.assertNotIn("已停车", self.panel.status_label.text())
                self.board.send(f"STOPPED {reason}\n")
                self.wait_for(lambda: not self.panel._armed)
                QTest.qWait(250)  # 至少经过两次MOTOR mode=0回读。
                self.assertIn(detail, self.panel.status_label.text())
                self.assertFalse(self.panel._armed)

    def test_cancel_pending_cruise_ignores_late_arm_and_never_sends_heartbeat(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.board.send_arm = self.board.send_disarm = False
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "ARM_SPEED 300 300 300 2500 2500 0 2000 4000 0" in self.board.lines)
        self.panel.stop_button.click()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.board.send("SPEED_ARMED 300 300 300 2500 2500 0 2000 4000 0\nDISARMED\n")
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))

    def test_switch_to_cruise_stops_and_return_to_manual_requires_rearm(self):
        self.arm()
        self.press(Qt.Key_W)
        before = len(self.board.drives())
        self.panel.mode_combo.setCurrentIndex(1)
        self.wait_for(lambda: not self.panel._disarming)
        self.assertIn("DISARM", self.board.lines)
        self.assertGreater(len(self.board.drives()), before)
        self.assertTrue(all(drive[1:] == (0, 0) for drive in self.board.drives()[before:]))
        self.assertFalse(self.panel._keys | self.panel._mouse_keys)
        self.assertTrue(all(not button.isEnabled()
                            for button in self.panel.direction_buttons.values()))
        count = len(self.board.commands())
        self.panel.mode_combo.setCurrentIndex(0)
        QTest.qWait(80)
        self.assertEqual(len(self.board.commands()), count)
        self.assertFalse(self.panel._armed)
        self.assertTrue(self.panel.power_spin.isEnabled())
        self.arm()
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_late_arm_reply_cannot_enable_cruise(self):
        self.board.send_arm = self.board.send_disarm = False
        self.connect()
        self.panel.arm_button.click()
        self.wait_for(lambda: "ARM" in self.board.lines)
        self.panel.mode_combo.setCurrentIndex(1)
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.board.send("ARMED\nDISARMED\n")
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.assertFalse(self.panel.cruise_start_button.isEnabled())
        self.assertFalse(self.board.drives())

    def test_autonomous_cruise_ignores_view_and_ack_delays(self):
        self.board.banner = b"VH2 READY 4000 300 CONTROL_AUTO_SPEED_CHECK\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.panel._can_drive = lambda: False
        self.board.send_acks = False
        self.panel._last_ack = time.monotonic() - 5
        self.panel._last_tick = time.monotonic() - 2
        self.panel._tick()
        self.panel.context_lost("观察画面暂停")
        self.window.hide()
        QTest.qWait(100)
        self.assertTrue(self.panel._armed)
        self.assertNotIn("DISARM", self.board.lines)
        self.assertFalse(any(line.startswith("CRUISE ") for line in self.board.lines))
        self.panel.disarm("明确停止")
        self.wait_for(lambda: "DISARM" in self.board.lines)

    def test_hold_diagonal_release_and_opposite_keys(self):
        self.arm()
        self.press(Qt.Key_W)
        self.assertEqual(self.board.drives()[-1][1:], (600, 600))
        self.wait_for(lambda: len(self.board.drives()) >= 4)
        self.assertGreaterEqual(len(self.board.drives()), 4)
        self.press(Qt.Key_D)
        self.assertEqual(self.board.drives()[-1][1:], (600, 0))
        self.release(Qt.Key_D)
        self.press(Qt.Key_S)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        self.release(Qt.Key_W)
        self.assertEqual(self.board.drives()[-1][1:], (-600, -600))
        self.release(Qt.Key_S)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        seqs = [drive[0] for drive in self.board.drives()]
        self.assertEqual(seqs, sorted(set(seqs)))

    def test_auto_repeat_release_does_not_drop_held_motion(self):
        self.arm()
        self.press(Qt.Key_A)
        for kind in (QEvent.KeyRelease, QEvent.KeyPress):
            QApplication.sendEvent(self.panel, QKeyEvent(kind, Qt.Key_A, Qt.NoModifier, "a", True))
        QTest.qWait(70)
        self.assertEqual(self.board.drives()[-1][1:], (-600, 600))
        self.release(Qt.Key_A)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_space_and_escape_wait_for_braking_and_show_mode_five(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED BRAKE\n"
        self.arm()
        self.press(Qt.Key_W)
        self.press(Qt.Key_Space)
        self.wait_for(lambda: "BRAKE" in self.board.lines and self.panel._disarming)
        self.assertNotIn("DISARM", self.board.lines)
        before = len(self.board.drives())
        deadline = self.panel._deadline
        self.press(Qt.Key_Escape)
        QTest.qWait(120)
        self.assertEqual(self.board.lines.count("BRAKE"), 1)
        self.assertEqual(len(self.board.drives()), before)
        self.assertEqual(self.panel._deadline, deadline)
        self.assertEqual(self.panel._board_mode, 5)
        self.assertIn("制动中", self.panel.motor_label.text())
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.board.send("DISARMED\n")
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.assertIn("完成停车流程", self.panel.status_label.text())

    def test_escape_requests_brake_and_timeout_does_not_claim_standstill(self):
        self.board.banner = b"VH2 READY 2500 300 CONTROL_AUTO_SPEED BRAKE\n"
        self.arm()
        self.press(Qt.Key_Escape)
        self.wait_for(lambda: "BRAKE" in self.board.lines)
        self.board.send("STOPPED stop_timeout\n")
        self.wait_for(lambda: not self.panel._disarming)
        self.assertIn("未确认停稳", self.panel.status_label.text())
        self.assertFalse(self.panel._armed)

    def test_emergency_stop_clears_keys_and_rearm_starts_zero(self):
        self.arm()
        self.press(Qt.Key_W)
        self.press(Qt.Key_Space)
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.board.lines[-1], "DISARM")
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        before = len(self.board.drives())
        self.panel.arm_button.click()
        self.wait_for(lambda: len(self.board.drives()) > before)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        self.assertFalse(self.panel._keys)

    def test_editor_focus_disarms_and_typing_works_when_disarmed(self):
        self.arm()
        self.press(Qt.Key_W)
        self.editor.setFocus()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        QTest.keyClicks(self.editor, "wasd")
        self.assertEqual(self.editor.text(), "wasd")

    def test_modified_shortcuts_stop_instead_of_driving(self):
        for modifier in (Qt.ControlModifier, Qt.AltModifier, Qt.MetaModifier):
            with self.subTest(modifier=modifier):
                self.arm()
                self.press(Qt.Key_W)
                before = len(self.board.drives())
                QApplication.sendEvent(self.panel, QKeyEvent(
                    QEvent.KeyPress, Qt.Key_S, modifier, "s",
                ))
                self.wait_for(lambda: not self.panel._disarming)
                self.assertFalse(self.panel._armed)
                self.assertEqual(self.board.drives()[-1][1:], (0, 0))
                self.assertTrue(all(drive[1:] == (0, 0) for drive in self.board.drives()[before:]))

    def test_window_deactivation_disarms(self):
        self.arm()
        self.press(Qt.Key_D)
        QApplication.sendEvent(self.window, QEvent(QEvent.WindowDeactivate))
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_video_loss_disarms(self):
        self.arm()
        self.press(Qt.Key_W)
        self.video_ok = False
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_opening_modal_dialog_disarms(self):
        self.arm()
        self.press(Qt.Key_W)
        dialog = QDialog(self.window)
        dialog.setModal(True)
        dialog.show()
        try:
            self.wait_for(lambda: "DISARM" in self.board.lines)
            self.assertFalse(self.panel._armed)
            self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        finally:
            dialog.close()

    def test_handshake_timeout_does_not_enable_controls(self):
        self.board.banner = b""
        self.panel.HANDSHAKE_SECONDS = 0.1
        self.panel.connect_button.click()
        self.wait_for(lambda: self.board.client is not None)
        self.wait_for(lambda: self.panel.socket.state() == QAbstractSocket.UnconnectedState)
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertFalse(self.board.lines)

    def test_event_loop_stall_cannot_resume_held_motion(self):
        self.arm()
        self.press(Qt.Key_W)
        count = len(self.board.drives())
        # Simulate a stalled GUI: the next timer must disconnect before writing.
        self.panel._last_tick = time.monotonic() - 0.31
        self.panel._tick()
        self.assertFalse(self.panel._armed)
        QTest.qWait(25)
        self.assertEqual(len(self.board.drives()), count)
        self.assertEqual(self.panel.socket.state(), QAbstractSocket.UnconnectedState)

    def test_missing_ack_disconnects_without_reconnect(self):
        self.arm()
        self.board.send_acks = False
        self.press(Qt.Key_W)
        self.wait_for(lambda: self.panel.socket.state() == QAbstractSocket.UnconnectedState)
        self.assertFalse(self.panel._armed)
        QTest.qWait(80)
        self.assertEqual(self.panel.socket.state(), QAbstractSocket.UnconnectedState)

    def test_old_pairing_server_is_rejected_with_update_message(self):
        self.board.banner = b"VH1 READY 1600 300\n"
        self.panel.connect_button.click()
        self.wait_for(lambda: "更新板端 main" in self.panel.status_label.text())
        self.assertEqual(self.panel.socket.state(), QAbstractSocket.UnconnectedState)
        self.assertFalse(self.panel._armed)
        self.assertFalse(self.board.lines)

    def test_late_armed_after_cancel_does_not_send_motion(self):
        self.board.send_arm = self.board.send_disarm = False
        self.connect()
        self.panel.arm_button.click()
        self.wait_for(lambda: "ARM" in self.board.lines)
        self.panel.disarm("取消启用")
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.board.send("ARMED\nDISARMED\n")
        self.wait_for(lambda: not self.panel._disarming)
        self.assertFalse(self.panel._armed)
        self.assertFalse(self.board.drives())

    def test_board_watchdog_notice_disarms_without_auto_rearm(self):
        for reason, detail in (("camera", "板端图像超时"),
                               ("timeout", "控制指令超时"),
                               ("disarmed", "遥控已停用")):
            with self.subTest(reason=reason):
                self.arm()
                self.press(Qt.Key_W)
                self.board.send(f"STOPPED {reason}\n")
                self.wait_for(lambda: not self.panel._armed)
                before = len(self.board.drives())
                QTest.qWait(100)
                self.assertEqual(len(self.board.drives()), before)
                self.assertEqual(self.panel.socket.state(), QAbstractSocket.ConnectedState)
                self.assertIn(detail, self.panel.status_label.text())

    def test_duplicate_ack_cannot_keep_dead_connection_alive(self):
        self.arm()
        self.wait_for(lambda: self.panel._ack_seq > 0)
        self.board.send_acks = False
        self.panel._last_ack -= 0.4
        self.board.send(f"ACK {self.panel._ack_seq}\n")
        self.wait_for(lambda: self.panel.socket.state() == QAbstractSocket.UnconnectedState)
        self.assertFalse(self.panel._armed)

    def test_increasing_but_delayed_ack_disconnects(self):
        self.board.send_acks = False
        self.arm()
        seq = self.board.drives()[-1][0]
        self.panel._pending_drives[seq] = time.monotonic() - 0.36
        self.board.send(f"ACK {seq}\n")
        self.wait_for(lambda: self.panel.socket.state() == QAbstractSocket.UnconnectedState)
        self.assertFalse(self.panel._armed)

    def test_old_pending_drive_times_out_even_after_recent_ack(self):
        self.arm()
        self.wait_for(lambda: self.panel._ack_seq > 0)
        self.board.send_acks = False
        self.press(Qt.Key_W)
        seq = self.board.drives()[-1][0]
        self.panel._pending_drives[seq] = time.monotonic() - 0.36
        self.panel._last_ack = time.monotonic()
        self.panel._tick()
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.panel.socket.state(), QAbstractSocket.UnconnectedState)

    def test_future_ack_and_bad_banner_disconnect(self):
        self.connect()
        self.board.send("ACK 999999\n")
        self.wait_for(lambda: not self.panel._ready)
        self.board.banner = b"HTTP/1.1 200 OK\n"
        self.panel.connect_button.click()
        self.wait_for(lambda: self.panel.socket.state() == QAbstractSocket.UnconnectedState)
        self.assertFalse(self.panel._armed)

    def test_busy_service_is_reported_as_occupied(self):
        self.board.banner = b"ERROR busy\n"
        self.panel.connect_button.click()
        self.wait_for(lambda: self.panel.socket.state() == QAbstractSocket.UnconnectedState)
        self.assertIn("占用", self.panel.status_label.text())
        self.assertNotIn("不兼容", self.panel.status_label.text())
        self.assertFalse(self.panel._armed)
        self.assertFalse(self.board.lines)

    def test_mouse_hold_release(self):
        self.arm()
        button = self.panel.direction_buttons["S"]
        QTest.mousePress(button, Qt.LeftButton)
        QTest.qWait(15)
        self.assertEqual(self.board.drives()[-1][1:], (-600, -600))
        QTest.mouseRelease(button, Qt.LeftButton)
        QTest.qWait(15)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_mouse_drag_out_and_release_clears_motion(self):
        self.arm()
        button = self.panel.direction_buttons["W"]
        QTest.mousePress(button, Qt.LeftButton)
        QTest.qWait(15)
        self.assertEqual(self.board.drives()[-1][1:], (600, 600))
        outside = QPoint(-15, -15)
        QApplication.sendEvent(button, QMouseEvent(
            QEvent.MouseMove, QPointF(outside), QPointF(button.mapToGlobal(outside)),
            Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
        ))
        QTest.mouseRelease(button, Qt.LeftButton, pos=outside)
        QTest.qWait(15)
        self.assertFalse(self.panel._mouse_keys)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))

    def test_axes_are_limited_to_selected_power(self):
        self.assertEqual(wheel_pwm({"W", "D"}, 600), (600, 0))
        self.assertEqual(wheel_pwm({"W", "S", "A", "D"}, 600), (0, 0))
        self.assertEqual(wheel_pwm({"S", "A"}, 600), (-600, 0))


    def test_esc_default_apply_stop_disconnect(self):
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())
        self.board.banner = b"VH2 READY 1600 300 ESC\n"
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.assertEqual((self.panel.esc_test_dialog.duty_spin.minimum(), self.panel.esc_test_dialog.duty_spin.maximum()), (5, 10))
        self.assertEqual(self.panel.esc_test_dialog.duty_spin.value(), 6)
        self.assertFalse(self.panel.esc_test_dialog.enable_check.isChecked())
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())
        self.panel.esc_test_dialog.enable_check.click()
        self.wait_for(lambda: "SET_ESC 1 600" in self.board.lines and not self.panel._esc_deadline)
        self.assertIn("6.00%", self.panel.esc_test_dialog.status_label.text())
        self.assertIn("1200 μs", self.panel.esc_test_dialog.status_label.text())
        self.panel.esc_test_dialog.duty_spin.setValue(7.5)
        self.panel.esc_test_dialog.apply_button.click()
        self.wait_for(lambda: "SET_ESC 1 750" in self.board.lines and not self.panel._esc_deadline)
        self.assertIn("7.50%", self.panel.esc_test_dialog.status_label.text())
        self.assertIn("1500 μs", self.panel.esc_test_dialog.status_label.text())
        self.assertNotIn("ARM", self.board.lines)
        self.panel.esc_test_dialog.enable_check.click()
        self.wait_for(lambda: "SET_ESC 0 750" in self.board.lines and not self.panel._esc_deadline)
        self.assertFalse(self.board.esc_enabled)
        self.assertEqual(self.board.esc_duty, 500)
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())
        self.panel.esc_test_dialog.enable_check.click()
        self.wait_for(lambda: self.board.esc_enabled and not self.panel._esc_deadline)
        self.panel.stop_button.click()
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel.esc_test_dialog.enable_check.isChecked())
        self.assertEqual(self.board.esc_duty, 500)
        self.panel._drop_connection("test")
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())
        self.assertFalse(self.panel._esc_known)

    def test_esc_uses_board_range_and_rejects_bad_feedback(self):
        self.board.banner = b"VH2 READY 1600 300 ESC\n"
        self.board.esc_limits = (600, 900)
        self.board.esc_duty = 600
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.assertEqual((self.panel.esc_test_dialog.duty_spin.minimum(), self.panel.esc_test_dialog.duty_spin.maximum()), (6, 9))
        self.assertEqual((self.panel.cruise_pressure_duty_spin.minimum(), self.panel.cruise_pressure_duty_spin.maximum()), (6, 9))
        self.panel._receive_esc("ESC_PWM 50 600 900 600 1 1000")
        self.assertFalse(self.panel._ready)
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())

    def test_space_stops_pressure_without_wheel_arm_from_any_control(self):
        self.board.banner = b"VH2 READY 1600 300 ESC_ONLY\n"
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        for widget in (self.panel, self.panel.esc_test_dialog.duty_spin.lineEdit(), self.panel.esc_test_dialog.enable_check):
            with self.subTest(focus=type(widget).__name__):
                if not self.panel._esc_enabled:
                    self.panel.esc_test_dialog.enable_check.click()
                    self.wait_for(lambda: self.panel._esc_enabled and not self.panel._esc_deadline)
                self.assertFalse(self.panel._armed)
                before = self.board.lines.count("DISARM")
                widget.setFocus()
                QTest.keyClick(widget, Qt.Key_Space)
                self.wait_for(lambda: self.board.lines.count("DISARM") > before
                              and not self.panel._disarming and not self.panel._esc_enabled)
                self.assertFalse(self.board.esc_enabled)
                self.assertEqual(self.board.esc_duty, 500)
                self.assertFalse(self.panel.esc_test_dialog.enable_check.isChecked())

    def test_space_stops_wheels_and_pressure_together(self):
        self.prepare_pressure_cruise()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed, timeout=1800)
        self.board.motor_left = self.board.motor_right = 600
        QTest.keyClick(self.panel, Qt.Key_Space)
        self.wait_for(lambda: not self.panel._disarming and not self.panel._esc_enabled)
        self.assertFalse(self.panel._armed)
        self.assertEqual((self.board.motor_left, self.board.motor_right, self.board.esc_duty), (0, 0, 500))

    def test_space_cancels_pressure_enable_before_confirmation(self):
        self.board.banner = b"VH2 READY 1600 300 ESC_ONLY\n"
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.panel.esc_test_dialog.enable_check.click()
        self.assertTrue(self.panel._esc_deadline)
        self.assertFalse(self.panel._esc_enabled)
        QTest.keyClick(self.panel, Qt.Key_Space)
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming
                      and not self.panel._esc_enabled)
        self.assertFalse(self.board.esc_enabled)
        self.assertEqual(self.board.esc_duty, 500)
        self.assertFalse(self.panel.esc_test_dialog.enable_check.isChecked())

    def test_esc_confirmation_timeout_disables_control(self):
        self.board.banner = b"VH2 READY 1600 300 ESC\n"
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.panel._esc_deadline = time.monotonic() - 1
        self.panel._tick()
        self.assertFalse(self.panel._ready)
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())

    def test_default_main_allows_pressure_but_cannot_arm_wheels(self):
        self.board.banner = b"VH2 READY 1600 300 ESC_ONLY\n"
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.assertFalse(self.panel.arm_button.isEnabled())
        self.assertFalse(self.panel.mode_combo.isEnabled())
        self.assertFalse(self.panel.cruise_controls.isVisible())
        self.assertFalse(self.panel.speed_test_button.isEnabled())
        self.assertFalse(self.panel.yaw_test_button.isEnabled())
        self.assertNotIn("请更新程序", self.panel.yaw_label.text())
        self.panel._toggle_arm()
        self.assertNotIn("ARM", self.board.lines)
        self.assertTrue(self.panel.esc_test_dialog.enable_check.isEnabled())
        self.panel.esc_test_dialog.enable_check.click()
        self.wait_for(lambda: self.board.esc_enabled and not self.panel._esc_deadline)
        self.assertEqual(self.board.esc_duty, 600)
        self.assertTrue(self.panel._esc_only)
        self.assertFalse(self.panel._armed)

    def prepare_pressure_cruise(self, lead=True):
        self.board.banner = (b"VH2 READY 5000 300 CONTROL_AUTO_SPEED_GS_TEST_CHECK "
                             + (b"ESC_LEAD\n" if lead else b"ESC\n"))
        self.panel.mode_combo.setCurrentIndex(1)
        self.connect()
        self.wait_for(lambda: self.panel._tuning_known and self.panel._board_mode == 0
                      and self.panel._esc_known and self.panel.cruise_start_button.isEnabled())
        self.panel.cruise_pressure_check.click()
        QTest.qWait(20)
        self.assertFalse(self.board.esc_enabled)
        self.assertFalse(any(line.startswith("SET_ESC ") for line in self.board.lines))

    def test_cruise_waits_one_second_with_pressure_on(self):
        self.prepare_pressure_cruise()
        requested = time.monotonic()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "负压预启动中" in self.panel.status_label.text())
        self.assertTrue(self.panel._arming)
        self.assertFalse(self.panel._armed)
        QTest.qWait(300)
        self.assertEqual(self.board.motor_mode, 0)
        self.assertTrue(self.board.esc_enabled)
        self.wait_for(lambda: self.panel._armed, timeout=1800)
        self.assertGreaterEqual(self.board.cruise_started_at - requested, 1.0)
        self.assertTrue(self.panel._esc_enabled)

    def test_space_cancels_pressure_wait_without_late_start(self):
        self.prepare_pressure_cruise()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "负压预启动中" in self.panel.status_label.text())
        QTest.keyClick(self.panel, Qt.Key_Space)
        self.wait_for(lambda: not self.panel._arming and not self.panel._disarming and not self.panel._esc_enabled)
        QTest.qWait(1100)
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.board.motor_mode, 0)
        self.assertFalse(self.board.esc_enabled)

    def test_pressure_off_cancels_cruise_wait(self):
        self.prepare_pressure_cruise()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "负压预启动中" in self.panel.status_label.text())
        self.panel.cruise_pressure_check.click()
        self.wait_for(lambda: not self.panel._arming and not self.panel._esc_enabled)
        QTest.qWait(1100)
        self.assertFalse(self.panel._armed)
        self.assertEqual(self.board.motor_mode, 0)

    def test_old_pressure_firmware_cannot_bypass_start_delay(self):
        self.prepare_pressure_cruise(lead=False)
        self.panel.cruise_start_button.click()
        QTest.qWait(20)
        self.assertFalse(self.panel._arming)
        self.assertNotIn("ARM_SAVED", self.board.lines)
        self.assertIn("更新板端", self.panel.status_label.text())

    def test_unchecked_pressure_starts_cruise_without_one_second_wait(self):
        self.prepare_pressure_cruise()
        self.panel.cruise_pressure_check.click()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("SET_ESC 0 600", self.board.lines)
        self.assertFalse(self.board.esc_enabled)
        self.assertFalse(self.board.cruise_timer.isActive())
        self.assertLess(self.board.lines.index("SET_ESC 0 600"), self.board.lines.index("ARM_SAVED"))

    def test_cruise_uses_selected_pressure_instead_of_standalone_test_duty(self):
        self.prepare_pressure_cruise()
        self.panel.cruise_pressure_duty_spin.setValue(7.5)
        self.panel.esc_test_button.click()
        self.panel.esc_test_dialog.duty_spin.setValue(9)
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "负压预启动中" in self.panel.status_label.text())
        self.assertEqual(self.board.esc_duty, 750)
        self.assertIn("SET_ESC 1 750", self.board.lines)
        self.assertFalse(self.panel.cruise_pressure_duty_spin.isEnabled())
        self.assertEqual(self.panel.cruise_pressure_duty_spin.value(), 7.5)
        self.assertFalse(self.panel.esc_test_dialog.enable_check.isEnabled())
        self.assertFalse(self.panel.esc_test_dialog.apply_button.isEnabled())
        self.panel.esc_test_dialog.close()  # 关闭未运行独立测试的窗口不应取消巡航。
        self.wait_for(lambda: self.panel._armed, timeout=1800)
        self.assertTrue(self.board.esc_enabled)

    def test_space_before_pressure_confirmation_never_sends_cruise_arm(self):
        self.prepare_pressure_cruise()
        self.board.reply_esc = False
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: self.board.esc_enabled)
        self.assertTrue(self.panel._pending_cruise)
        self.assertNotIn("ARM_SAVED", self.board.lines)
        QTest.keyClick(self.panel.cruise_pressure_check, Qt.Key_Space)
        self.wait_for(lambda: not self.panel._arming and not self.panel._disarming)
        self.board.send("ESC_PWM 50 500 1000 600 1 600\n")  # 急停前的迟到确认不能续发ARM。
        self.board.send_esc()
        QTest.qWait(1100)
        self.assertNotIn("ARM_SAVED", self.board.lines)
        self.assertFalse(self.board.esc_enabled)
        self.assertFalse(self.panel._armed)

    def test_rejected_pressure_setup_cancels_cruise_before_arm(self):
        self.prepare_pressure_cruise()
        self.board.esc_error = "range"
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        self.assertNotIn("ARM_SAVED", self.board.lines)
        self.assertFalse(self.board.esc_enabled)
        self.assertFalse(self.panel._pending_cruise)

    def test_standalone_esc_test_is_separate_and_blocks_wheel_start(self):
        self.prepare_pressure_cruise()
        self.panel.esc_test_button.click()
        dialog = self.panel.esc_test_dialog
        self.assertTrue(dialog.isWindow())
        self.assertTrue(dialog.isVisible())
        self.assertFalse(self.board.esc_enabled)  # 打开二级窗口不输出。
        self.assertIs(dialog.duty_spin.window(), dialog)
        self.assertIs(self.panel.cruise_pressure_check.window(), self.window)
        dialog.enable_check.click()
        self.wait_for(lambda: self.board.esc_enabled and not self.panel._esc_deadline)
        self.assertFalse(self.panel.cruise_start_button.isEnabled())
        self.assertFalse(self.panel.speed_test_button.isEnabled())
        self.assertFalse(self.panel.yaw_test_button.isEnabled())
        self.panel._toggle_arm(True)
        self.assertNotIn("ARM_SAVED", self.board.lines)
        self.assertEqual(self.board.motor_mode, 0)
        dialog.close()
        self.wait_for(lambda: not self.panel._disarming and not self.panel._esc_enabled)
        self.assertEqual(self.board.esc_duty, 500)
        self.panel.esc_test_button.click()
        QTest.qWait(20)
        self.assertFalse(self.board.esc_enabled)  # 重开测试窗口不会自动恢复。
        self.assertTrue(self.panel.cruise_pressure_check.isChecked())

    def test_closing_test_window_cancels_pending_esc_enable(self):
        self.board.banner = b"VH2 READY 1600 300 ESC_ONLY\n"
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.panel.esc_test_dialog.enable_check.click()
        self.assertTrue(self.panel._esc_deadline)
        self.panel.esc_test_dialog.close()
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        self.assertFalse(self.board.esc_enabled)
        self.assertEqual(self.board.motor_mode, 0)

    def test_close_stops_test_even_if_disable_is_rejected(self):
        self.board.banner = b"VH2 READY 1600 300 ESC_ONLY\n"
        self.connect()
        self.wait_for(lambda: self.panel._esc_known)
        self.panel.esc_test_button.click()
        self.panel.esc_test_dialog.enable_check.click()
        self.wait_for(lambda: self.board.esc_enabled and not self.panel._esc_deadline)
        self.board.esc_error = "range"
        self.panel.esc_test_dialog.enable_check.click()
        self.panel.esc_test_dialog.close()  # 关闭输出还没确认时，关闭窗口仍必须发送急停。
        self.wait_for(lambda: "DISARM" in self.board.lines and not self.panel._disarming)
        self.assertFalse(self.board.esc_enabled)
        self.assertFalse(self.panel._esc_test_active)

    def test_main_pressure_selection_is_visible_and_only_applied_on_cruise_start(self):
        self.prepare_pressure_cruise()
        spin = self.panel.cruise_pressure_duty_spin
        self.assertIs(spin.window(), self.window)
        self.assertTrue(spin.isVisible())
        self.assertTrue(spin.isEnabled())
        self.assertEqual((spin.minimum(), spin.maximum(), spin.value()), (5, 10, 6))
        spin.setValue(7.2)
        QTest.qWait(20)
        self.assertFalse(self.board.esc_enabled)
        self.assertFalse(any(line.startswith("SET_ESC ") for line in self.board.lines))
        self.panel.esc_test_button.click()
        self.assertEqual(self.panel.esc_test_dialog.duty_spin.value(), 6)
        self.panel.esc_test_dialog.duty_spin.setValue(8)
        self.assertEqual(spin.value(), 7.2)
        self.panel.esc_test_dialog.close()
        self.panel.cruise_start_button.click()
        self.wait_for(lambda: "负压预启动中" in self.panel.status_label.text())
        self.assertEqual(self.board.esc_duty, 720)
        self.assertEqual(self.board.motor_mode, 0)
        self.assertFalse(spin.isEnabled())
        QTest.keyClick(spin.lineEdit(), Qt.Key_Space)
        self.wait_for(lambda: not self.panel._disarming and not self.panel._esc_enabled)
        self.assertTrue(spin.isEnabled())
        self.assertEqual(spin.value(), 7.2)


if __name__ == "__main__":
    unittest.main()
