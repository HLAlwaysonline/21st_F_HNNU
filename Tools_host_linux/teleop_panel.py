"""Momentary WASD control for the board's opt-in vision-host TCP endpoint."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QTextEdit,
    QVBoxLayout, QWidget,
)


def wheel_pwm(keys: set[str], power: int) -> tuple[int, int]:
    """Positive wheels drive forward; positive steering turns right."""
    forward = int("W" in keys) - int("S" in keys)
    turn = int("D" in keys) - int("A" in keys)
    left, right = forward + turn, forward - turn
    scale = max(1, abs(left), abs(right))
    return round(left * power / scale), round(right * power / scale)


class TeleopPanel(QGroupBox):
    HEARTBEAT_SECONDS = 0.05
    ACK_TIMEOUT_SECONDS = 0.35
    HANDSHAKE_SECONDS = 2.0
    MAX_BUFFER = 4096
    MAX_QUEUED_BYTES = 128
    KEY_NAMES = {
        Qt.Key_W: "W", Qt.Key_S: "S", Qt.Key_A: "A", Qt.Key_D: "D",
    }

    def __init__(self, parent: QWidget, can_drive: Callable[[], bool]) -> None:
        super().__init__("小车遥控（按住行驶，松开停车）", parent)
        self._main_window = parent.window()
        self._can_drive = can_drive
        self._ready = False
        self._arming = False
        self._armed = False
        self._disarming = False
        self._closed = False
        self._service = ""
        self._active_cruise = False
        self._requested_pwm = (1400, 200, 240)
        self._rx = bytearray()
        self._keys: set[str] = set()
        self._mouse_keys: set[str] = set()
        self._seq = 0
        self._ack_seq = 0
        self._pending_drives: dict[int, float] = {}
        self._arm_first_seq = 1
        self._last_ack = 0.0
        self._last_drive = 0.0
        self._deadline = 0.0
        self._last_tick = time.monotonic()
        self.setFocusPolicy(Qt.StrongFocus)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 6, 9, 6)
        layout.setSpacing(5)
        connection_row = QHBoxLayout()
        connection_row.setSpacing(8)
        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("板子 IP")
        self.host_edit.setMaximumWidth(180)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(8090)
        self.port_spin.setFixedWidth(86)
        self.connect_button = QPushButton("连接遥控")
        self.connect_button.clicked.connect(self._toggle_connection)
        self.arm_button = QPushButton("启用 WASD")
        self.arm_button.clicked.connect(self._toggle_arm)
        self.power_spin = QSpinBox()
        # Board handshake supplies the active firmware limit; keep this only
        # as a conservative pre-connection value.
        self.power_spin.setRange(0, 4000)
        self.power_spin.setValue(600)
        self.power_spin.setSingleStep(100)
        self.power_spin.setFixedWidth(86)
        self.power_spin.setToolTip("左右轮 PWM 上限；更改前先停用遥控")
        self.stop_button = QPushButton("急停 / 停用（空格 / Esc）")
        self.stop_button.setStyleSheet(
            "QPushButton { background:#b8272e;color:white;font-weight:bold;padding:5px 9px; }"
        )
        self.stop_button.clicked.connect(lambda: self.disarm("已急停，请重新启用"))
        for widget in (
            QLabel("板子 IP"), self.host_edit, QLabel("端口"), self.port_spin,
            self.connect_button, self.arm_button, QLabel("手动 PWM"),
            self.power_spin,
        ):
            connection_row.addWidget(widget)
        connection_row.addStretch(1)
        layout.addLayout(connection_row)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["手动遥控", "自动巡航"])
        self.mode_combo.setFixedWidth(135)
        mode_row.addWidget(QLabel("控制模式"))
        mode_row.addWidget(self.mode_combo)
        self.cruise_controls = QWidget()
        cruise_row = QHBoxLayout(self.cruise_controls)
        cruise_row.setContentsMargins(0, 0, 0, 0)
        cruise_row.setSpacing(8)
        self.gear_combo = QComboBox()
        self.gear_combo.addItems([f"{gear} 档（待标定）" for gear in range(1, 6)])
        self.gear_combo.setFixedWidth(160)
        self.cruise_pwm_spin = QSpinBox()
        self.cruise_pwm_spin.setRange(1, 2500)
        self.cruise_pwm_spin.setValue(1400)
        self.cruise_pwm_spin.setSingleStep(50)
        self.cruise_pwm_spin.setFixedWidth(86)
        self.cruise_pwm_spin.setToolTip("直行基础PWM；停车修改，点击启动后由板端确认；不保证恒速")
        self.turn_pwm_spin = QSpinBox()
        self.turn_pwm_spin.setRange(1, 5000)
        self.turn_pwm_spin.setValue(200)
        self.turn_pwm_spin.setSingleStep(50)
        self.turn_pwm_spin.setFixedWidth(86)
        self.turn_pwm_spin.setToolTip("每侧修正上限，可超过基础PWM让内轮反转；最终每轮遵守板端限幅；不是转向增益")
        self.turn_kp_spin = QDoubleSpinBox()
        self.turn_kp_spin.setRange(0.10, 50.00)
        self.turn_kp_spin.setDecimals(2)
        self.turn_kp_spin.setValue(2.40)
        self.turn_kp_spin.setSingleStep(0.10)
        self.turn_kp_spin.setFixedWidth(86)
        self.turn_kp_spin.setToolTip("PWM/(度/秒)，决定角速度误差放大倍数；停车修改，先架空调试，过大会振荡或反转")
        self.cruise_start_button = QPushButton("启动巡航（暂不可用）")
        self.cruise_start_button.setEnabled(False)
        self.cruise_start_button.clicked.connect(lambda: self._toggle_arm(True))
        self.cruise_note = QLabel("巡航控制流程尚未接入；各档速度待标定。")
        self.cruise_note.setWordWrap(True)
        for widget in (QLabel("速度档位"), self.gear_combo,
                       QLabel("巡航目标PWM"), self.cruise_pwm_spin,
                       QLabel("转向上限±PWM"), self.turn_pwm_spin,
                       QLabel("转向KP"), self.turn_kp_spin,
                       self.cruise_start_button):
            cruise_row.addWidget(widget)
        cruise_row.addWidget(self.cruise_note, 1)
        mode_row.addWidget(self.cruise_controls, 1)
        layout.addLayout(mode_row)

        drive_row = QHBoxLayout()
        drive_row.setSpacing(8)
        self.direction_buttons: dict[str, QPushButton] = {}
        for key, title in (("W", "前进"), ("S", "后退"), ("A", "左转"), ("D", "右转")):
            button = QPushButton(f"{key} {title}")
            button.setFocusPolicy(Qt.NoFocus)
            button.setFixedWidth(84)
            button.pressed.connect(lambda name=key: self._mouse_direction(name, True))
            button.released.connect(lambda name=key: self._mouse_direction(name, False))
            self.direction_buttons[key] = button
            drive_row.addWidget(button)
        self.status_label = QLabel("未连接遥控；先连接实时图像和板端遥控服务")
        self.status_label.setWordWrap(True)
        drive_row.addWidget(self.stop_button)
        drive_row.addWidget(self.status_label, 1)
        layout.addLayout(drive_row)

        self.socket = QTcpSocket(self)
        self.socket.setReadBufferSize(self.MAX_BUFFER)
        self.socket.connected.connect(self._connected)
        self.socket.readyRead.connect(self._read_ready)
        self.socket.disconnected.connect(self._disconnected)
        self.socket.errorOccurred.connect(self._socket_error)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(25)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        QApplication.instance().installEventFilter(self)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.cruise_pwm_spin.valueChanged.connect(self._pwm_edited)
        self.turn_pwm_spin.valueChanged.connect(self._pwm_edited)
        self.turn_kp_spin.valueChanged.connect(self._pwm_edited)
        self._refresh_controls()

    def _pwm_edited(self) -> None:
        self.disarm("巡航参数已修改，已停用；重新点击启动才应用")

    def _mode_changed(self, index: int) -> None:
        self.disarm("已切回手动遥控，请重新启用 WASD" if index == 0
                    else "已切换巡航，请确认板端模式后点击启动")

    def suggest_host(self, source: str) -> None:
        if self.socket.state() != QAbstractSocket.UnconnectedState:
            return
        try:
            parsed = urlsplit(source if "://" in source else "//" + source)
            host = parsed.hostname
        except ValueError:
            return
        if host and not source.startswith("/") and not source.isdecimal():
            self.host_edit.setText(host)

    def _refresh_controls(self) -> None:
        manual = self.mode_combo.currentIndex() == 0
        self.setTitle("小车遥控（按住行驶，松开停车）" if manual else "自动巡航（需持续连接）")
        self.cruise_controls.setVisible(not manual)
        connected = self.socket.state() != QAbstractSocket.UnconnectedState
        self.connect_button.setText("断开遥控" if connected else "连接遥控")
        self.host_edit.setEnabled(not connected)
        self.port_spin.setEnabled(not connected)
        self.power_spin.setEnabled(manual and not (self._armed or self._arming))
        self.arm_button.setEnabled(manual and not self._service and self._ready and not self._disarming)
        self.arm_button.setText("停用 WASD" if self._armed or self._arming else "启用 WASD")
        for button in self.direction_buttons.values():
            button.setEnabled(manual and self._armed and not self._active_cruise)
        self.gear_combo.setEnabled(False)  # 不开放未标定的速度档位。
        editable = not manual and not (self._armed or self._arming or self._disarming)
        self.cruise_pwm_spin.setEnabled(editable)
        self.turn_pwm_spin.setEnabled(editable)
        self.turn_kp_spin.setEnabled(editable)
        self.cruise_start_button.setEnabled(
            not manual and bool(self._service) and self._ready and not self._disarming)
        self.cruise_start_button.setText("停止巡航" if self._active_cruise and (self._armed or self._arming)
                                         else "启动巡航")
        values = ("已确认" if self._armed else "待应用") + (
            f"目标PWM{self.cruise_pwm_spin.value()}，转向上限±{self.turn_pwm_spin.value()}，KP{self.turn_kp_spin.value():g}")
        self.cruise_note.setText("只联调：实际PWM=0；" + values if self._service == "CRUISE_TUNE_CHECK"
            else "动力巡航：" + values + f"；单轮限幅±{self.cruise_pwm_spin.maximum()}，允许内轮反转，先架空验收" if self._service == "CRUISE_TUNE"
            else "当前服务仅支持手动遥控；板端须以巡航模式启动。")

    def _clear_inputs(self) -> None:
        self._keys.clear()
        self._mouse_keys.clear()
        for button in self.direction_buttons.values():
            button.setDown(False)

    def _toggle_connection(self) -> None:
        if self.socket.state() != QAbstractSocket.UnconnectedState:
            self._drop_connection("遥控已断开")
            return
        host = self.host_edit.text().strip()
        if not host or "://" in host or "/" in host or any(c.isspace() for c in host):
            self.status_label.setText("请填写板子 IP 或主机名，图像流端口与遥控端口不同")
            return
        self._clear_inputs()
        self._rx.clear()
        self._ready = self._arming = self._armed = self._disarming = False
        self._service = ""
        self._active_cruise = False
        self._seq = self._ack_seq = 0
        self._pending_drives.clear()
        self._deadline = time.monotonic() + self.HANDSHAKE_SECONDS
        self.status_label.setText("正在连接遥控服务…")
        self.socket.connectToHost(host, self.port_spin.value())
        self._refresh_controls()

    def _connected(self) -> None:
        self.socket.setSocketOption(QAbstractSocket.LowDelayOption, 1)
        self.status_label.setText("已连接，等待板端遥控握手…")
        self._refresh_controls()

    def _drop_connection(self, reason: str) -> None:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] {reason}", flush=True)
        # abort discards Qt's queued motion commands; the board stops on EOF.
        self._ready = self._arming = self._armed = self._disarming = False
        self._clear_inputs()
        self._deadline = 0.0
        self._pending_drives.clear()
        self.socket.abort()
        self._rx.clear()
        self.status_label.setText(reason)
        self._refresh_controls()

    def _disconnected(self) -> None:
        if self._ready or self._deadline:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] 遥控连接由对端或网络断开", flush=True)
        self._ready = self._arming = self._armed = self._disarming = False
        self._clear_inputs()
        self._deadline = 0.0
        self._pending_drives.clear()
        self.status_label.setText("遥控连接已断开，已停用")
        self._refresh_controls()

    def _socket_error(self, _error: QAbstractSocket.SocketError) -> None:
        self._drop_connection("遥控连接异常，已停用：" + self.socket.errorString())

    def _write(self, line: str) -> bool:
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return False
        data = line.encode("ascii")
        if self.socket.bytesToWrite() + len(data) > self.MAX_QUEUED_BYTES:
            self._drop_connection("遥控发送阻塞，已断开停车")
            return False
        if self.socket.write(data) != len(data):
            self._drop_connection("遥控发送失败，已断开停车")
            return False
        return True

    @staticmethod
    def _is_editor(widget: object) -> bool:
        while isinstance(widget, QWidget):
            if isinstance(widget, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
                return True
            if isinstance(widget, QComboBox) and widget.isEditable():
                return True
            widget = widget.parentWidget()
        return False

    def _context_ok(self) -> bool:
        app = QApplication.instance()
        return (
            (self.mode_combo.currentIndex() == 1) == self._active_cruise
            and app.activeWindow() is self._main_window
            and self.isVisible()
            and self._main_window.isVisible()
            and not self._main_window.isMinimized()
            and app.activeModalWidget() is None
            and app.activePopupWidget() is None
            and not self._is_editor(app.focusWidget())
            and self._can_drive()
        )

    def _toggle_arm(self, cruise: bool = False) -> None:
        if (self.mode_combo.currentIndex() == 1) != cruise or bool(self._service) != cruise:
            return
        if self._armed or self._arming:
            self.disarm("遥控已停用")
            return
        if not self._ready or self._disarming:
            return
        self._active_cruise = cruise
        self.setFocus(Qt.OtherFocusReason)
        if not self._context_ok():
            self.status_label.setText("启用失败：请保持上位机在前台，并连接正在更新的实时图像")
            return
        self._clear_inputs()
        self._arming = True
        self._deadline = time.monotonic() + self.HANDSHAKE_SECONDS
        self._requested_pwm = (self.cruise_pwm_spin.value(), self.turn_pwm_spin.value(),
                               int(round(self.turn_kp_spin.value() * 100)))
        pwm, turn, kp100 = self._requested_pwm
        if self._write(f"ARM_CRUISE {pwm} {turn} {kp100}\n" if cruise else "ARM\n"):
            self.status_label.setText("正在启用，等待板端确认…")
        self._refresh_controls()

    def disarm(self, reason: str = "遥控已停用") -> None:
        was_active = self._armed or self._arming
        if was_active:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] {reason}", flush=True)
        self._clear_inputs()
        if self._armed and not self._active_cruise:
            # A zero command is queued immediately, followed by protocol disarm.
            self._send_drive()
        self._armed = self._arming = False
        if was_active and self._ready:
            self._disarming = True
            self._deadline = time.monotonic() + self.ACK_TIMEOUT_SECONDS
            self._write("DISARM\n")
        if was_active or self.socket.state() != QAbstractSocket.UnconnectedState:
            self.status_label.setText(reason)
        self._refresh_controls()

    def _send_drive(self) -> None:
        if not self._armed:
            return
        left, right = (wheel_pwm(self._keys | self._mouse_keys, self.power_spin.value())
                       if self.mode_combo.currentIndex() == 0 else (0, 0))
        self._seq += 1
        self._last_drive = time.monotonic()
        command = f"CRUISE {self._seq}\n" if self._active_cruise else f"DRIVE {self._seq} {left} {right}\n"
        if self._write(command):
            self._pending_drives[self._seq] = self._last_drive
            if len(self._pending_drives) > 128:
                self._drop_connection("遥控待确认指令过多，已断开停车")
                return
            pwm, turn, kp100 = self._requested_pwm
            confirmation = f"已确认目标PWM{pwm} · 转向上限±{turn} · KP{kp100 / 100:g}"
            self.status_label.setText((("巡航只联调 · 实际PWM=0 · " if self._service == "CRUISE_TUNE_CHECK"
                else "巡航已启用 · ") + confirmation) if self._active_cruise
                else f"遥控已启用 · 左轮 {left} / 右轮 {right} · 松键停车")

    def _mouse_direction(self, key: str, pressed: bool) -> None:
        if not self._armed or self._active_cruise:
            return
        if not self._context_ok():
            self.disarm("画面或操作焦点已变化，遥控已停用")
            return
        if pressed:
            self._mouse_keys.add(key)
        else:
            self._mouse_keys.discard(key)
        self._send_drive()

    def _read_ready(self) -> None:
        self._rx.extend(bytes(self.socket.readAll()))
        if len(self._rx) > self.MAX_BUFFER:
            self._drop_connection("遥控响应过长，已断开")
            return
        while b"\n" in self._rx:
            raw, _, rest = self._rx.partition(b"\n")
            self._rx = bytearray(rest)
            if len(raw) > 128:
                self._drop_connection("遥控响应格式错误，已断开")
                return
            try:
                line = raw.decode("ascii").rstrip("\r")
            except UnicodeDecodeError:
                self._drop_connection("遥控响应编码错误，已断开")
                return
            self._handle_line(line)
            if self.socket.state() != QAbstractSocket.ConnectedState:
                return

    def _handle_line(self, line: str) -> None:
        now = time.monotonic()
        if not self._ready:
            if line == "ERROR busy":
                self._drop_connection("板端遥控服务已被另一条连接占用；请先断开旧遥控端，失效连接回收后重连")
                return
            if line.startswith("VH1 READY "):
                self._drop_connection("板端仍是配对码版本，请更新板端 main 后再连接")
                return
            if re.fullmatch(r"VH2 READY [0-9]+ [0-9]+ CRUISE(?:_CHECK|_PWM(?:_CHECK)?)?", line):
                self._drop_connection("板端巡航不支持反向/KP调参，请更新main后重连")
                return
            match = re.fullmatch(r"VH2 READY ([0-9]{1,5}) ([0-9]{1,4})(?: (CRUISE_TUNE|CRUISE_TUNE_CHECK))?", line)
            if not match or not 1 <= int(match[1]) <= 10000 or not 100 <= int(match[2]) <= 300:
                self._drop_connection("不是兼容的遥控服务，请检查板端程序和端口")
                return
            self.power_spin.setMaximum(int(match[1]))
            self._service = match[3] or ""
            if self._service:
                maximum = min(int(match[1]), 2500)
                self.cruise_pwm_spin.setMaximum(maximum)
                self.turn_pwm_spin.setMaximum(2 * maximum)
            self._ready = True
            self._deadline = 0.0
            self.status_label.setText("遥控已连接 · 未启用，点击“启用 WASD”后按住 WASD 行驶"
                                      if self.mode_combo.currentIndex() == 0 else
                                      "已连接 · 请确认模式，点击启动巡航")
            self._refresh_controls()
            return
        cruise_arm = re.fullmatch(r"CRUISE_ARMED ([0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,5})", line)
        if line == "ARMED" or cruise_arm:
            if self._disarming:
                return  # DISARM is already queued behind an in-flight ARM.
            if (not self._arming or bool(cruise_arm) != self._active_cruise or
                    (cruise_arm and tuple(map(int, cruise_arm.groups())) != self._requested_pwm)):
                self._drop_connection("板端意外启用遥控，已断开停车")
                return
            if not self._context_ok():
                self.disarm("启用条件已变化，遥控已停用")
                return
            self._arming = False
            self._armed = True
            self._deadline = 0.0
            self._last_ack = self._last_tick = now
            self._arm_first_seq = self._seq + 1
            self._pending_drives.clear()
            self._clear_inputs()
            self._send_drive()
            self._refresh_controls()
        elif line == "DISARMED":
            self._armed = self._arming = self._disarming = False
            self._deadline = 0.0
            self._pending_drives.clear()
            self._clear_inputs()
            self._refresh_controls()
        elif re.fullmatch(r"ACK [0-9]{1,18}", line):
            seq = int(line[4:])
            if seq > self._seq or seq <= 0:
                self._drop_connection("遥控确认序号错误，已断开停车")
            elif seq > self._ack_seq:
                sent_at = self._pending_drives.get(seq)
                if sent_at is not None and now - sent_at > self.ACK_TIMEOUT_SECONDS:
                    self._drop_connection("遥控指令确认延迟过大，已断开停车")
                    return
                self._ack_seq = seq
                self._pending_drives = {
                    pending_seq: stamp for pending_seq, stamp in self._pending_drives.items()
                    if pending_seq > seq
                }
                if self._armed and seq >= self._arm_first_seq:
                    self._last_ack = now
        elif line.startswith("STOPPED "):
            self._armed = self._arming = self._disarming = False
            self._deadline = 0.0
            self._pending_drives.clear()
            self._clear_inputs()
            detail = {"timeout": "控制指令超时", "camera": "板端图像超时",
                      "disarmed": "巡航已停用" if self._active_cruise else "遥控已停用",
                      "vision": "视觉无效或过期",
                      "imu": "IMU无效或过期", "encoder": "编码器异常",
                      "period": "控制周期超限", "control_io": "控制设备读取失败",
                      "control_not_ready": "控制尚未就绪", "gyro_direction": "Z轴方向未确认",
                      "config": "控制参数非法"}.get(line[8:], line[8:])
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] 板端已停车：{detail}", flush=True)
            self.status_label.setText(f"板端已停车：{detail}；请检查后重新启用")
            self._refresh_controls()
        else:
            self._drop_connection("板端遥控错误，已断开停车：" + line)

    def _tick(self) -> None:
        now = time.monotonic()
        gap = now - self._last_tick
        self._last_tick = now
        if self._deadline and now > self._deadline:
            self._drop_connection("遥控握手或停用确认超时，已断开")
            return
        if self._armed or self._arming:
            if not self._context_ok():
                self.disarm("当前实时画面超过1秒未更新，遥控已停用"
                            if not self._can_drive() else
                            "窗口失焦、面板不可见或正在编辑，遥控已停用")
                return
        if self._armed:
            oldest_pending = next(iter(self._pending_drives.values()), now)
            if (gap >= 0.30 or now - self._last_ack > self.ACK_TIMEOUT_SECONDS
                    or now - oldest_pending > self.ACK_TIMEOUT_SECONDS):
                self._drop_connection(
                    "遥控响应超时，已断开停车，请重新连接 "
                    f"（界面间隔{gap * 1000:.0f}ms / "
                    f"应答间隔{(now - self._last_ack) * 1000:.0f}ms / "
                    f"最早待确认{(now - oldest_pending) * 1000:.0f}ms）")
            elif now - self._last_drive >= self.HEARTBEAT_SECONDS:
                self._send_drive()

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if self._closed or not (self._armed or self._arming):
            return False
        kind = event.type()
        if kind in (QEvent.KeyPress, QEvent.KeyRelease):
            key = event.key()
            if key in (Qt.Key_Space, Qt.Key_Escape):
                if kind == QEvent.KeyPress:
                    self.disarm("已急停，请重新启用")
                return True
            if kind == QEvent.KeyPress and event.modifiers() & (
                Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier
            ):
                self.disarm("正在使用快捷键，遥控已停用")
                return False
            if key in self.KEY_NAMES and self._armed and not self._active_cruise:
                if event.isAutoRepeat():
                    return True
                if not self._context_ok():
                    self.disarm("画面或操作焦点已变化，遥控已停用")
                    return False
                name = self.KEY_NAMES[key]
                if kind == QEvent.KeyPress:
                    self._keys.add(name)
                else:
                    self._keys.discard(name)
                self._send_drive()
                return True
        elif kind in (QEvent.FocusIn, QEvent.MouseButtonPress) and self._is_editor(watched):
            self.disarm("正在编辑参数，遥控已停用")
        elif kind == QEvent.WindowDeactivate and watched is self._main_window:
            self.disarm("窗口失去焦点，遥控已停用")
        elif kind in (QEvent.Hide, QEvent.Close, QEvent.WindowStateChange) and watched in (self._main_window, self):
            self.disarm("遥控窗口已关闭或最小化，遥控已停用")
        elif kind == QEvent.ApplicationStateChange:
            if QApplication.instance().applicationState() != Qt.ApplicationActive:
                self.disarm("上位机已切换到后台，遥控已停用")
        elif kind == QEvent.Show and isinstance(watched, QWidget) and watched.isModal():
            self.disarm("对话框已打开，遥控已停用")
        return False

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.timer.stop()
        QApplication.instance().removeEventFilter(self)
        self._drop_connection("遥控已关闭")
