"""Momentary WASD control for the board's opt-in vision-host TCP endpoint."""

from __future__ import annotations

import re
import time
import json
from pathlib import Path
from collections.abc import Callable
from urllib.parse import urlsplit

from PySide6.QtCore import QEvent, QIODevice, QSaveFile, QSignalBlocker, QTimer, Qt
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QTextEdit,
    QVBoxLayout, QWidget,
)
from esc_pwm_dialog import EscPwmDialog
from speed_loop_dialog import SpeedLoopDialog
from yaw_loop_dialog import YawLoopDialog
from cruise_gears import CruiseGears
from host_paths import data_directory

DEFAULT_CONFIG_PATH = data_directory("vision-host", "cruise_params.json")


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
    BRAKE_TIMEOUT_SECONDS = 1.5
    MAX_BUFFER = 4096
    MAX_QUEUED_BYTES = 128
    KEY_NAMES = {
        Qt.Key_W: "W", Qt.Key_S: "S", Qt.Key_A: "A", Qt.Key_D: "D",
    }

    def __init__(self, parent: QWidget, can_drive: Callable[[], bool], config_path: Path | None = None) -> None:
        super().__init__("小车遥控（按住行驶，松开停车）", parent)
        self._main_window = parent.window()
        self._can_drive = can_drive
        self._ready = False
        self._arming = False
        self._armed = False
        self._disarming = False
        self._closed = False
        self._brake_supported = self._brake_pending = False
        self._service = ""
        self._esc_supported = self._esc_known = False
        self._esc_enabled = self._esc_only = False
        self._esc_lead = False
        self._esc_deadline = 0.0
        self._esc_test_active = False
        self._pending_cruise = ""
        self._cruise_after_sync = False
        self._active_cruise = False
        self._active_speed_test = False
        self._active_yaw_test = False
        self.yaw_test_dialog = None
        self._yaw_stamp = 0.0
        self._yaw_text = ""
        self._angle_stamp = 0.0
        self._angle_text = ""
        self._test_target_mps = 0.0
        self.speed_test_dialog = None
        self._requested_speed = (300, 300, 300, 5000, 5000, 0, 2000, 4000, 0)
        self.config_path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
        self._tuning_dirty = self._tuning_known = self._save_failed = False
        self._draft_board = ""
        self._board_tuning = self._tuning_inflight = None
        self._board_mode = None
        self._tuning_deadline = 0.0
        self._motor_pending = self._motor_stamp = self._motor_query_at = 0.0
        self._motor_pending_at = 0.0
        self._motor_seq = 0
        self._motor_text = "板端PWM：左 — / 右 —（未连接）"
        self._board_stop_text = ""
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
        self.power_spin.setRange(0, 5000)
        self.power_spin.setValue(600)
        self.power_spin.setSingleStep(100)
        self.power_spin.setFixedWidth(86)
        self.power_spin.setToolTip("左右轮 PWM 上限；更改前先停用遥控")
        self.stop_button = QPushButton("急停 / 停用（空格 / Esc）")
        self.stop_button.setStyleSheet(
            "QPushButton { background:#b8272e;color:white;font-weight:bold;padding:5px 9px; }"
        )
        self.stop_button.clicked.connect(lambda: self.disarm("已急停，请重新启用", force=True))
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
        self.cruise_speed_spin = QDoubleSpinBox()
        self.cruise_speed_spin.setRange(0.001, 7.000)
        self.cruise_speed_spin.setDecimals(3)
        self.cruise_speed_spin.setValue(0.300)
        self.cruise_speed_spin.setSingleStep(0.050)
        self.cruise_speed_spin.setFixedWidth(86)
        self.cruise_speed_spin.setToolTip("目标车速，单位米/秒；编码器反馈分别闭环调节两轮PWM；停车修改后重新启动")
        self.turn_speed_spin = QDoubleSpinBox()
        self.turn_speed_spin.setRange(0.001, 7.000)
        self.turn_speed_spin.setDecimals(3)
        self.turn_speed_spin.setValue(0.300)
        self.turn_speed_spin.setSingleStep(0.050)
        self.turn_speed_spin.setFixedWidth(86)
        self.turn_speed_spin.setToolTip("每侧目标速度修正上限，单位米/秒；大于基础车速时允许内轮反转；最终PWM受独立限幅")
        self.turn_kp_spin = QDoubleSpinBox()
        self.turn_kp_spin.setRange(-150.00, 150.00)
        self.turn_kp_spin.setDecimals(2)
        self.turn_kp_spin.setValue(3.00)
        self.turn_kp_spin.setSingleStep(0.10)
        self.turn_kp_spin.setFixedWidth(86)
        self.turn_kp_spin.setToolTip("毫米/秒/(度/秒)，范围−150～+150；负值反转P修正，可能形成正反馈；0只关闭P，不关闭D；停车架空调试")
        self.turn_kd_spin = QDoubleSpinBox()
        self.turn_kd_spin.setRange(0.000, 50.000)
        self.turn_kd_spin.setDecimals(3)
        self.turn_kd_spin.setValue(0.000)
        self.turn_kd_spin.setSingleStep(0.001)
        self.turn_kd_spin.setFixedWidth(86)
        self.turn_kd_spin.setToolTip("位置式PD的KD，单位毫米/秒/(度/秒²)；默认0关闭D，停车架空小步调试，D会放大噪声和目标跳变")
        self.cruise_start_button = QPushButton("启动巡航（暂不可用）")
        self.cruise_start_button.setToolTip("板端停帧或识别丢线时沿用最后有效偏差，目标速度逐步降低；从最后有效结果起满500毫秒停车，需手动重启。电脑图传或观察网络延迟不影响巡航；IMU与控制故障仍立即停车。")
        self.cruise_start_button.setEnabled(False)
        self.cruise_start_button.clicked.connect(lambda: self._toggle_arm(True))
        self.cruise_note = QLabel("巡航控制流程尚未接入；各档速度待标定。")
        self.cruise_note.setWordWrap(True)
        for widget in (QLabel("目标车速m/s"), self.cruise_speed_spin,
                       QLabel("转向速度差±m/s"), self.turn_speed_spin,
                       QLabel("小偏差P"), self.turn_kp_spin,
                       QLabel("转向KD"), self.turn_kd_spin,
                       self.cruise_start_button):
            cruise_row.addWidget(widget)
        cruise_row.addWidget(self.cruise_note, 1)
        mode_row.addWidget(self.cruise_controls, 1)
        layout.addLayout(mode_row)

        limits_row = QHBoxLayout()
        self.left_limit_spin = QSpinBox()
        self.right_limit_spin = QSpinBox()
        for spin in (self.left_limit_spin, self.right_limit_spin):
            spin.setRange(1, 5000)
            spin.setValue(5000)
            spin.setSingleStep(50)
            spin.setFixedWidth(86)
            spin.setToolTip("本轮正反向PWM绝对值上限；停车修改，手动/巡航启动时由板端确认")
        self.motor_label = QLabel(self._motor_text)
        self.motor_label.setWordWrap(True)
        for widget in (QLabel("左轮限幅±PWM"), self.left_limit_spin,
                       QLabel("右轮限幅±PWM"), self.right_limit_spin):
            limits_row.addWidget(widget)
        limits_row.addWidget(self.motor_label, 1)
        layout.addLayout(limits_row)

        esc_row = QHBoxLayout()
        self.cruise_pressure_check = QCheckBox("巡航时启用负压（先运行1秒）")
        self.cruise_pressure_check.setToolTip("勾选只选择巡航流程；点击启动巡航后才开启负压，默认6%。")
        self.cruise_pressure_check.clicked.connect(self._pressure_option_changed)
        self.cruise_pressure_duty_spin = QDoubleSpinBox()
        self.cruise_pressure_duty_spin.setRange(5, 10)  # 连接后以板端公布范围为准。
        self.cruise_pressure_duty_spin.setDecimals(2)
        self.cruise_pressure_duty_spin.setSingleStep(0.1)
        self.cruise_pressure_duty_spin.setValue(6)
        self.cruise_pressure_duty_spin.setSuffix(" %")
        self.cruise_pressure_duty_spin.setFixedWidth(110)
        self.cruise_pressure_duty_spin.setToolTip("巡航负压强度，以PWM占空比调节；停车设置，启动巡航时应用，默认6%。")
        self.esc_test_button = QPushButton("电调独立测试…")
        self.esc_test_button.clicked.connect(self.open_esc_test)
        esc_row.addWidget(self.cruise_pressure_check)
        esc_row.addWidget(QLabel("负压强度（占空比）"))
        esc_row.addWidget(self.cruise_pressure_duty_spin)
        esc_row.addWidget(self.esc_test_button)
        esc_row.addStretch()
        layout.addLayout(esc_row)
        self.esc_test_dialog = EscPwmDialog(self)
        self.yaw_label = QLabel("角速度 °/s：目标 — / 实测 —（未连接）")
        self.yaw_label.setWordWrap(True)
        self.yaw_label.setToolTip("板端陀螺仪角速度，右转为正；约10次/秒刷新，超过0.5秒无有效样本即隐藏旧值。")
        layout.addWidget(self.yaw_label)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("速度PID（左右独立计算，共用增益）"))
        self.speed_kp_spin, self.speed_ki_spin, self.speed_kd_spin = QSpinBox(), QSpinBox(), QSpinBox()
        for title, spin, value, maximum in (("KP", self.speed_kp_spin, 2000, 100000),
                                            ("KI", self.speed_ki_spin, 4000, 100000),
                                            ("KD", self.speed_kd_spin, 0, 10000)):
            spin.setRange(0, maximum)
            spin.setValue(value)
            spin.setFixedWidth(95)
            spin.setToolTip("速度误差采用米/秒、时间采用秒；这是待实车标定的增益，修改后重新启动")
            speed_row.addWidget(QLabel(title))
            speed_row.addWidget(spin)
        speed_row.addStretch()
        layout.addLayout(speed_row)

        schedule_row = QHBoxLayout()
        self.turn_kp_high_spin, self.turn_e1_spin, self.turn_e2_spin = (QDoubleSpinBox() for _ in range(3))
        for title, spin, value, maximum in (
            ("大偏差P", self.turn_kp_high_spin, 3, 150),
            ("小偏差阈值E1", self.turn_e1_spin, 5, 319.99),
            ("大偏差阈值E2", self.turn_e2_spin, 20, 320),
        ):
            spin.setRange(0, maximum); spin.setDecimals(2); spin.setValue(value)
            spin.setFixedWidth(90)
            spin.setToolTip("按控制视觉偏差绝对值连续插值；阈值沿用320像素控制标尺。要求大偏差P≥小偏差P，0≤E1<E2≤320。")
            schedule_row.addWidget(QLabel(title)); schedule_row.addWidget(spin)
        self.vision_gain_spin = QDoubleSpinBox()
        self.vision_gain_spin.setRange(0.01, 20.00)
        self.vision_gain_spin.setDecimals(2)
        self.vision_gain_spin.setValue(2.00)
        self.vision_gain_spin.setSingleStep(0.10)
        self.vision_gain_spin.setFixedWidth(90)
        self.vision_gain_spin.setToolTip("目标角速度=视觉比例×控制偏差，再限幅±720°/s；范围0.01～20，默认2；停车修改，与档位一起保存。")
        schedule_row.addWidget(QLabel("视觉比例"))
        schedule_row.addWidget(self.vision_gain_spin)
        self.tuning_save_button = QPushButton("同步/重试保存")
        self.tuning_save_button.clicked.connect(self._retry_tuning_save)
        self.speed_test_button = QPushButton("独立速度环调试")
        self.speed_test_button.clicked.connect(self.open_speed_test)
        self.yaw_test_button = QPushButton("相对角度保持测试")
        self.yaw_test_button.clicked.connect(self.open_yaw_test)
        self.tuning_label = QLabel("参数修改后自动缓存；连接新版板端并停车后自动保存到小车。")
        self.tuning_label.setWordWrap(True)
        schedule_row.addWidget(self.tuning_save_button); schedule_row.addWidget(self.speed_test_button)
        schedule_row.addWidget(self.yaw_test_button)
        schedule_row.addWidget(self.tuning_label, 1)
        layout.addLayout(schedule_row)
        self.turn_kp_spin.setToolTip("新版板端中作为小偏差P，E1以内使用此值，E1至E2连续过渡到大偏差P。旧板端仍为固定P。")
        self._tuning_spins = (
            self.cruise_speed_spin, self.turn_speed_spin, self.turn_kp_spin,
            self.left_limit_spin, self.right_limit_spin, self.turn_kd_spin,
            self.speed_kp_spin, self.speed_ki_spin, self.speed_kd_spin,
            self.turn_kp_high_spin, self.turn_e1_spin, self.turn_e2_spin, self.vision_gain_spin,
        )
        self._tuning_scales = (1000, 1000, 100, 1, 1, 1000, 1, 1, 1, 100, 100, 100, 100)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True); self.save_timer.setInterval(500)
        self.save_timer.timeout.connect(self._save_tuning)
        self.gears = CruiseGears(self)
        gear_row = QHBoxLayout()
        gear_row.addWidget(QLabel("参数档位"))
        gear_row.addWidget(self.gear_combo)
        gear_row.addWidget(self.gears.save_button)
        gear_row.addWidget(self.gears.add_button)
        gear_row.addWidget(self.gears.label, 1)
        layout.addLayout(gear_row)
        self._load_tuning_cache()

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
        self.cruise_speed_spin.valueChanged.connect(self._pwm_edited)
        self.turn_speed_spin.valueChanged.connect(self._pwm_edited)
        self.turn_kp_spin.valueChanged.connect(self._pwm_edited)
        self.turn_kd_spin.valueChanged.connect(self._pwm_edited)
        self.left_limit_spin.valueChanged.connect(self._pwm_edited)
        self.right_limit_spin.valueChanged.connect(self._pwm_edited)
        for spin in (self.speed_kp_spin, self.speed_ki_spin, self.speed_kd_spin):
            spin.valueChanged.connect(self._pwm_edited)
        for spin in (self.turn_kp_high_spin, self.turn_e1_spin, self.turn_e2_spin, self.vision_gain_spin):
            spin.valueChanged.connect(self._pwm_edited)
        self.power_spin.valueChanged.connect(self._cache_tuning)
        self._refresh_controls()

    def _uses_schedule(self) -> bool:
        return self._service.startswith("CONTROL_AUTO_SPEED_GS")

    def open_esc_test(self) -> None:
        self.esc_test_dialog.show()
        self.esc_test_dialog.raise_()
        self._refresh_controls()

    def _pressure_option_changed(self) -> None:
        if self._active_cruise and (self._arming or self._armed):
            self.disarm("负压巡航选项已取消，本次巡航已停止", force=True)
        self._refresh_controls()

    def _set_esc(self, enabled: bool, duty: int) -> None:
        if self._write(f"SET_ESC {int(enabled)} {duty}\n"):
            self._esc_deadline = time.monotonic() + 3
            self.esc_test_dialog.status_label.setText("电调：等待板端确认…")
        self._refresh_controls()

    def _apply_esc(self) -> None:
        if (not (self._ready and self._esc_supported and self._esc_known)
                or self._esc_deadline or self._armed or self._arming or self._disarming
                or (self._service and self._board_mode != 0) or not self.esc_test_dialog.isVisible()):
            return
        enabled = self.esc_test_dialog.enable_check.isChecked()
        self._esc_test_active = self._esc_test_active or enabled  # 关闭确认前仍由测试窗口负责急停。
        self._set_esc(enabled, round(self.esc_test_dialog.duty_spin.value() * 100))

    def _receive_esc(self, line: str) -> None:
        if line.startswith("ESC_ERROR "):
            self._esc_deadline = 0.0
            self._esc_test_active = self._esc_enabled
            with QSignalBlocker(self.esc_test_dialog.enable_check):
                self.esc_test_dialog.enable_check.setChecked(self._esc_test_active and self._esc_enabled)
            self.esc_test_dialog.status_label.setText("负压：板端拒绝设置（" + line[10:] + "）")
            if self._pending_cruise:
                self.disarm("负压设置被拒绝，巡航已取消", force=True)
            self._refresh_controls()
            return
        match = re.fullmatch(r"ESC_PWM ([0-9]{1,6}) ([0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,5}) ([01]) ([0-9]{1,5})", line)
        if not match:
            self._drop_connection("电调PWM反馈格式错误")
            return
        frequency, lower, upper, start, enabled, duty = map(int, match.groups())
        if not (frequency > 0 and 0 <= lower <= duty <= upper <= 10000 and lower <= start <= upper):
            self._drop_connection("电调PWM反馈范围错误")
            return
        first_status = not self._esc_known
        self._esc_known = True
        self._esc_enabled = bool(enabled)
        if not enabled:
            self._esc_test_active = False
        self._esc_deadline = 0.0
        self.cruise_pressure_duty_spin.setRange(lower / 100, upper / 100)
        with QSignalBlocker(self.esc_test_dialog.enable_check):
            self.esc_test_dialog.enable_check.setChecked(self._esc_test_active and self._esc_enabled)
        with QSignalBlocker(self.esc_test_dialog.duty_spin):
            self.esc_test_dialog.duty_spin.setRange(lower / 100, upper / 100)
            if enabled or first_status:
                if not self.gears.supported or enabled and self._esc_test_active:
                    self.esc_test_dialog.duty_spin.setValue((duty if enabled else start) / 100)
        self.esc_test_dialog.status_label.setText(
            f"负压{'已开启' if enabled else '已关闭'} · 板端已设 {duty/100:.2f}% · {frequency} Hz · 高电平 {duty*100/frequency:.0f} μs"
            f" · 范围 {lower/100:g}%～{upper/100:g}%（本次运行）")
        if self._pending_cruise:
            request, self._pending_cruise = self._pending_cruise, ""
            expected_enabled, expected_duty = self._cruise_esc_target
            if self._esc_enabled != expected_enabled or (enabled and duty != expected_duty):
                self.disarm("负压状态与巡航请求不一致，已取消启动", force=True)
            elif self._arming and self._active_cruise and not self._disarming:
                self._deadline = time.monotonic() + self.HANDSHAKE_SECONDS
                if self._write(request):
                    self.status_label.setText("负压设置已确认，等待板端启动巡航…")
        self._refresh_controls()

    def _clear_esc(self) -> None:
        self._esc_supported = self._esc_known = False
        self._esc_enabled = self._esc_only = False
        self._esc_lead = False
        self._esc_deadline = 0.0
        self._esc_test_active = False
        self._pending_cruise = ""
        with QSignalBlocker(self.esc_test_dialog.enable_check):
            self.esc_test_dialog.enable_check.setChecked(False)
        self.esc_test_dialog.status_label.setText("负压：连接已断开，输出状态未知")

    def open_speed_test(self) -> None:
        if self.speed_test_dialog is None:
            self.speed_test_dialog = SpeedLoopDialog(self)
            if self.gears.values:
                self.gears.restore_dialog("speed")
        elif not self.gears.supported and not self.gears.values:
            self.speed_test_dialog.target_spin.setValue(self._test_target_mps)
            for spin, source in zip(self.speed_test_dialog.pid_spins,
                    (self.speed_kp_spin, self.speed_ki_spin, self.speed_kd_spin)):
                spin.setValue(source.value())
        self.speed_test_dialog.show()
        self.speed_test_dialog.raise_()
        self._refresh_controls()

    def open_yaw_test(self) -> None:
        if self.yaw_test_dialog is None:
            self.yaw_test_dialog = YawLoopDialog(self)
            if self.gears.values:
                self.gears.restore_dialog("angle")
        if not self.gears.supported and not self.gears.values and not (self._armed or self._arming):
            self.yaw_test_dialog.kp_spin.setValue(self.turn_kp_spin.value())
            self.yaw_test_dialog.kd_spin.setValue(self.turn_kd_spin.value())
        self.yaw_test_dialog.show()
        self.yaw_test_dialog.raise_()
        self._refresh_controls()

    def start_yaw_test(self, values) -> None:
        if (self._cruise_after_sync or self._esc_test_active or self._esc_deadline or not self._ready or "_ANGLE" not in self._service or self._arming or self._disarming
                or self._board_mode != 0 or self._armed or not self._tuning_known or self._tuning_dirty
                or self._tuning_inflight is not None):
            self.yaw_test_dialog.status_label.setText("请连接支持角度保持测试的新版板端、停车并等待参数同步完成。")
            return
        if values[1] <= 0:
            self.yaw_test_dialog.status_label.setText("角度保持需要角速度KP大于0，请先确认角速度环参数。")
            return
        self._clear_inputs()
        self._active_cruise = False
        self._active_yaw_test = self._arming = True
        self._angle_stamp = 0.0
        self._requested_yaw = tuple(values)
        self._deadline = time.monotonic() + self.HANDSHAKE_SECONDS
        if self._write("ANGLE_TEST " + " ".join(map(str, values)) + "\n"):
            self.yaw_test_dialog.status_label.setText("等待板端记录零位并确认相对转角目标…")
        self._refresh_controls()

    def start_speed_test(self, values) -> None:
        if (self._cruise_after_sync or self._esc_test_active or self._esc_deadline or not self._ready or "_GS_TEST" not in self._service or self._disarming or self._arming
                or self._active_cruise and self._armed or self._board_mode not in (0, 3)
                or not self._tuning_known or not self._active_speed_test and self._tuning_dirty
                or self._tuning_inflight is not None or self._armed and not self._active_speed_test):
            self.speed_test_dialog.status_label.setText("请连接新版板端、停止巡航并等待参数同步完成。")
            return
        if not (values[1] or values[2]):
            self.speed_test_dialog.status_label.setText("速度KP和KI不能同时为0。")
            return
        self._clear_inputs()
        self._active_cruise = False
        self._active_speed_test = True
        self._requested_test = tuple(values)
        self._test_target_mps = values[0] / 1000
        self._arming = True
        self._deadline = time.monotonic() + self.HANDSHAKE_SECONDS
        if self._write("SPEED_TEST " + " ".join(map(str, values)) + "\n"):
            self.speed_test_dialog.status_label.setText("等待板端确认速度目标和PID…")
        self._refresh_controls()

    def _endpoint(self) -> str:
        return f"{self.host_edit.text().strip()}:{self.port_spin.value()}"

    def _tuning_values(self) -> tuple[int, ...]:
        return tuple(round(spin.value() * scale) for spin, scale in zip(self._tuning_spins, self._tuning_scales))

    @staticmethod
    def _valid_tuning(values) -> bool:
        return (isinstance(values, (list, tuple)) and len(values) == 13 and all(type(v) is int for v in values)
                and 1 <= values[0] <= 7000 and 1 <= values[1] <= 7000
                and 0 <= values[2] <= values[9] <= 15000
                and 1 <= values[3] <= 5000 and 1 <= values[4] <= 5000
                and 0 <= values[5] <= 50000 and 0 <= values[6] <= 100000
                and 0 <= values[7] <= 100000 and 0 <= values[8] <= 10000
                and bool(values[6] or values[7]) and 0 <= values[10] < values[11] <= 32000 and 1 <= values[12] <= 2000)

    def _set_tuning_values(self, values) -> None:
        for spin, value, scale in zip(self._tuning_spins, values, self._tuning_scales):
            with QSignalBlocker(spin):
                spin.setValue(value / scale if isinstance(spin, QDoubleSpinBox) else value)

    def _load_tuning_cache(self) -> None:
        try:
            saved = json.loads(self.config_path.read_text())
            if saved.get("version") == 1 and isinstance(saved.get("values"), list) and len(saved["values"]) == 12:
                saved["values"].append(200)
                cached = saved.get("gears", {})
                if isinstance(cached, dict):
                    saved["gears"] = {key: values[:12] + [200] + values[12:]
                                      for key, values in cached.items() if isinstance(values, list) and len(values) == 25}
                saved["version"] = 2
            if saved.get("version") != 2 or not self._valid_tuning(saved.get("values")):
                raise ValueError("参数格式或范围错误")
            self._set_tuning_values(saved["values"])
            self.host_edit.setText(str(saved.get("host", "")))
            self.port_spin.setValue(int(saved.get("port", 8090)))
            self.power_spin.setValue(int(saved.get("manual_pwm", 600)))
            target = saved.get("test_target_mps", 0.0)
            if isinstance(target, (int, float)) and 0 <= target <= 7:
                self._test_target_mps = float(target)
            self._draft_board = str(saved.get("board", ""))
            self._tuning_dirty = bool(saved.get("pending", False))
            self.gears.load_cache(saved)
            self.tuning_label.setText("已恢复上次参数；待同步到小车。" if self._tuning_dirty else "已恢复上次参数；连接后核对小车保存值。")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as error:
            self.tuning_label.setText(f"电脑参数缓存无效，使用默认值：{error}")

    def _cache_tuning(self, *_args) -> bool:
        values = self._tuning_values()
        if not self._valid_tuning(values):
            return False
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(dict(version=2, values=values, board=self._draft_board,
                host=self.host_edit.text().strip(), port=self.port_spin.value(),
                manual_pwm=self.power_spin.value(), test_target_mps=self._test_target_mps,
                pending=self._tuning_dirty, gears=self.gears.cached,
                selected_gear=self.gears.selected, gear_count=self.gear_combo.count()), ensure_ascii=False).encode()
            target = QSaveFile(str(self.config_path))
            if not target.open(QIODevice.WriteOnly) or target.write(data) != len(data) or not target.commit():
                raise OSError(target.errorString())
            return True
        except OSError as error:
            self.tuning_label.setText(f"电脑缓存保存失败：{error}；不能确认电脑已保存。")
            return False

    def _schedule_tuning_save(self) -> None:
        if (self._ready and self._uses_schedule() and self._tuning_known and self._tuning_dirty
                and self._board_mode == 0 and not (self._armed or self._arming or self._disarming)
                and self._tuning_inflight is None and not self._save_failed and not self.save_timer.isActive()
                and not self.gears.pending):
            self.save_timer.start()

    def _retry_tuning_save(self) -> None:
        self._save_failed = False
        self._schedule_tuning_save()

    def _save_tuning(self) -> None:
        if not (self._ready and self._uses_schedule() and self._tuning_known and self._tuning_dirty
                and self._board_mode == 0 and not (self._armed or self._arming or self._disarming)
                and self._tuning_inflight is None):
            return
        values = self._tuning_values()
        if not self._valid_tuning(values):
            self.tuning_label.setText("参数非法：要求0≤小P≤大P、0≤E1<E2≤320，速度KP/KI不能同时为0；未保存到小车。")
            return
        if (self.gears.update_tuning(values) if self.gears.supported else
                self._write("SET_TUNING " + " ".join(map(str, values)) + "\n")):
            self._tuning_inflight = values
            self._tuning_deadline = time.monotonic() + 5
            self.tuning_label.setText("正在保存到小车，等待板端落盘确认…")
        self._refresh_controls()

    def _receive_tuning(self, line: str) -> None:
        parts = line.split()
        self._tuning_deadline = 0.0
        if parts[0] == "TUNING_ERROR":
            self._cruise_after_sync = False
            self._tuning_inflight = None; self._save_failed = True
            detail = {"persist": "小车本地文件写入失败", "busy": "小车尚未停车", "config": "参数非法"}.get(
                parts[1] if len(parts) == 2 else "", "板端拒绝保存")
            self.tuning_label.setText(detail + "；未确认保存，可停车后点击同步/重试。")
            self._refresh_controls()
            return
        try:
            values = tuple(map(int, parts[2:]))
            if parts[1] != "2" or not self._valid_tuning(values):
                raise ValueError()
        except (ValueError, IndexError):
            self._drop_connection("板端控制参数版本或范围错误；请配套更新板端main和上位机")
            return
        if parts[0] == "TUNING_SAVED":
            if self._tuning_inflight is None or values != self._tuning_inflight:
                self._drop_connection("板端保存确认与请求不一致，未确认保存")
                return
            self._tuning_inflight = None
            self._tuning_dirty = values != self._tuning_values()
        elif not (self._tuning_dirty and self._draft_board == self._endpoint()):
            # 新板端/没有未同步草稿时，以板端完整读回值为准，禁止用界面默认值冒充运行参数。
            self._set_tuning_values(values)
            self._tuning_dirty = False
        else:
            self._tuning_dirty = values != self._tuning_values()
        self._board_tuning = values; self._tuning_known = True; self._save_failed = False
        if self.yaw_test_dialog is not None and not (self._armed or self._arming):
            self.yaw_test_dialog.kp_spin.setValue(values[2] / 100)
            self.yaw_test_dialog.kd_spin.setValue(values[5] / 1000)
        self._draft_board = self._endpoint()
        if self._cache_tuning():
            self.tuning_label.setText("电脑草稿已保存，待停车后同步到小车。" if self._tuning_dirty
                                      else "小车参数已确认，电脑缓存已保存；重启后恢复，仍须手动启动巡航。")
        self._schedule_tuning_save()
        self._refresh_controls()

    def context_lost(self, reason: str) -> None:
        if not (self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED")):
            self.disarm(reason)

    def _pwm_edited(self) -> None:
        self.disarm("控制参数已修改，已停用；重新启用才应用")
        self._tuning_dirty = True; self._save_failed = False
        self._draft_board = self._endpoint()
        cached = self._cache_tuning()
        if not self._valid_tuning(self._tuning_values()):
            self.tuning_label.setText("参数非法：要求0≤小P≤大P、0≤E1<E2≤320；未保存到小车。")
        elif cached:
            self.tuning_label.setText("参数已改，待同步；连接新版板端且停车后自动保存。")
        self.save_timer.stop()
        self._schedule_tuning_save()
        self._refresh_controls()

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

    def _refresh_yaw_feedback(self) -> None:
        if not self._ready:
            text = "角速度 °/s：目标 — / 实测 —（未连接）"
        elif self._esc_only:
            text = "角速度 °/s：默认视觉与负压入口不采集"
        elif "_YAW" not in self._service:
            text = "角速度 °/s：目标 — / 实测 —（板端版本不支持，请更新程序）"
        elif not self._yaw_stamp or time.monotonic() - self._yaw_stamp > 0.5:
            text = "角速度 °/s：目标 — / 实测 —（未收到、失效或数据过期）"
        else:
            text = self._yaw_text
        self.yaw_label.setText(text)
        if self.yaw_test_dialog is not None:
            self.yaw_test_dialog.yaw_label.setText(text)
            fresh_angle = self._active_yaw_test and self._angle_stamp and time.monotonic() - self._angle_stamp <= 0.5
            self.yaw_test_dialog.angle_label.setText(self._angle_text if fresh_angle else
                "相对转角 °：目标 — / 已转 — / 剩余 —（未启用、无效或数据过期）")

    def _refresh_controls(self) -> None:
        self._refresh_yaw_feedback()
        esc_editable = self._ready and self._esc_supported and self._esc_known and not self._esc_deadline
        idle = not (self._armed or self._arming or self._disarming or self._cruise_after_sync) and self._board_mode in (None, 0)
        test_editable = esc_editable and idle and (not self._service or self._board_mode == 0)
        self.esc_test_dialog.enable_check.setEnabled(test_editable)
        self.esc_test_dialog.duty_spin.setEnabled(test_editable)
        self.esc_test_dialog.apply_button.setEnabled(test_editable and self._esc_test_active and self._esc_enabled)
        self.esc_test_dialog.stop_button.setEnabled(self._ready and self._esc_test_active and not self._disarming)
        self.esc_test_button.setEnabled(not (self._armed or self._arming or self._disarming or self._cruise_after_sync))
        self.cruise_pressure_check.setEnabled(not self._esc_only and not self._disarming
            and (idle or self._active_cruise and self.cruise_pressure_check.isChecked()))
        self.cruise_pressure_duty_spin.setEnabled(self.cruise_pressure_check.isChecked()
            and idle and not self._esc_only and not self._esc_deadline)
        wheels_available = not (self._esc_test_active or self._esc_deadline)
        manual = self.mode_combo.currentIndex() == 0
        self.setTitle("视觉与负压（两轮电机禁用）" if self._esc_only else
                      "小车遥控（按住行驶，松开停车）" if manual else "自动巡航（板端独立运行）")
        self.cruise_controls.setVisible(not manual and not self._esc_only)
        connected = self.socket.state() != QAbstractSocket.UnconnectedState
        self.connect_button.setText("断开遥控" if connected else "连接遥控")
        self.host_edit.setEnabled(not connected)
        self.port_spin.setEnabled(not connected)
        self.power_spin.setEnabled(manual and not self._esc_only and not (self._armed or self._arming))
        self.arm_button.setEnabled((wheels_available or self._armed or self._arming) and manual and not self._esc_only and self._ready and not self._disarming and not (self._active_speed_test or self._active_yaw_test))
        self.mode_combo.setEnabled(not self._esc_only and not (self._active_speed_test or self._active_yaw_test))
        self.arm_button.setText("停用 WASD" if self._armed or self._arming else "启用 WASD")
        for button in self.direction_buttons.values():
            button.setEnabled(manual and self._armed and not self._active_cruise and not (self._active_speed_test or self._active_yaw_test))
        editable = not self._esc_only and not manual and not (self._armed or self._arming or self._disarming)
        self.cruise_speed_spin.setEnabled(editable)
        self.turn_speed_spin.setEnabled(editable)
        self.turn_kp_spin.setEnabled(editable)
        self.turn_kd_spin.setEnabled(editable)
        for spin in (self.turn_kp_high_spin, self.turn_e1_spin, self.turn_e2_spin, self.vision_gain_spin):
            spin.setEnabled(editable and (self._uses_schedule() or not self._ready))
        for spin in (self.speed_kp_spin, self.speed_ki_spin, self.speed_kd_spin):
            spin.setEnabled(editable)
        limits_editable = not self._esc_only and not (self._armed or self._arming or self._disarming) and (bool(self._service) or not self._ready)
        self.left_limit_spin.setEnabled(limits_editable)
        self.right_limit_spin.setEnabled(limits_editable)
        self.cruise_start_button.setEnabled(
            not manual and self._service.startswith("CONTROL_AUTO_SPEED") and self._ready and not self._disarming
            and not (self._active_speed_test or self._active_yaw_test)
            and (wheels_available or self._armed or self._arming)
            and (not self._uses_schedule() or self._armed or self._arming or
                 self._valid_tuning(self._tuning_values()) and self._tuning_known and self._board_mode == 0))
        self.tuning_save_button.setEnabled(self._ready and self._uses_schedule() and self._board_mode == 0
            and not (self._armed or self._arming or self._disarming) and self._tuning_inflight is None)
        self.speed_test_button.setEnabled(wheels_available and not self._esc_only and not (self._armed or self._arming or self._disarming or self._cruise_after_sync))
        self.yaw_test_button.setEnabled(wheels_available and not self._esc_only and not (self._armed or self._arming or self._disarming or self._cruise_after_sync))
        if self.yaw_test_dialog is not None:
            dialog = self.yaw_test_dialog
            dialog.apply_button.setEnabled(wheels_available and self._ready and "_ANGLE" in self._service
                and not (self._arming or self._armed or self._disarming or self._cruise_after_sync) and self._board_mode == 0
                and self._tuning_inflight is None
                and self._tuning_known and not self._tuning_dirty)
            dialog.fixed_label.setText("板端已保存速度PID：" +
                (f"KP={self._board_tuning[6]} KI={self._board_tuning[7]} KD={self._board_tuning[8]}；"
                 f"轮速修正限幅±{self._board_tuning[1]/1000:g}m/s；左右PWM限幅{self._board_tuning[3]}/{self._board_tuning[4]}"
                 if self._tuning_known else "尚未读回，请先连接并同步参数。"))
            dialog.motor_label.setText(self.motor_label.text())
            for spin in (dialog.target_spin, dialog.angle_kp_spin, dialog.rate_limit_spin, dialog.kp_spin, dialog.kd_spin):
                spin.setEnabled(not (self._armed or self._arming or self._disarming))
            for button in dialog.target_buttons:
                button.setEnabled(not (self._armed or self._arming or self._disarming))
            if self._ready and "_ANGLE" not in self._service:
                dialog.status_label.setText("此板端版本不支持角度保持测试，请更新板端程序；启动禁用。")
        if self.speed_test_dialog is not None:
            self.speed_test_dialog.apply_button.setEnabled(wheels_available and self._ready and "_GS_TEST" in self._service
                and not (self._arming or self._disarming or self._cruise_after_sync) and self._board_mode in (0, 3)
                and not (self._armed and not self._active_speed_test) and self._tuning_inflight is None
                and self._tuning_known and (self._active_speed_test or not self._tuning_dirty))
            self.speed_test_dialog.motor_label.setText(self.motor_label.text())
        self.cruise_start_button.setText("取消启动" if self._cruise_after_sync else
                                         "停止巡航" if self._active_cruise and (self._armed or self._arming)
                                         else "启动巡航")
        values = ("已确认" if self._armed else "待应用") + (
            f"目标{self.cruise_speed_spin.value():.3f}m/s，转向速度差±{self.turn_speed_spin.value():.3f}m/s，KP{self.turn_kp_spin.value():g}，KD{self.turn_kd_spin.value():g}")
        if self._uses_schedule():
            values = ("待同步草稿：" if self._tuning_dirty else "板端已保存：" if self._tuning_known else "等待板端读回：") + (
                f"目标{self.cruise_speed_spin.value():.3f}m/s，修正±{self.turn_speed_spin.value():.3f}m/s，"
                f"P{self.turn_kp_spin.value():g}→{self.turn_kp_high_spin.value():g}，"
                f"E1/E2={self.turn_e1_spin.value():g}/{self.turn_e2_spin.value():g}，KD{self.turn_kd_spin.value():g}")
        if self.turn_kp_spin.value() < 0:
            values += "；警告：负KP反转P项，勿直接落地运行"
        limits = (f"单轮限幅±{self.left_limit_spin.value()}" if self.left_limit_spin.value() == self.right_limit_spin.value()
                  else f"左右限幅{self.left_limit_spin.value()}/{self.right_limit_spin.value()}")
        self.cruise_note.setText("只联调：两轮电机PWM=0；" + values if self._service.endswith("_CHECK")
            else "动力巡航：" + values + f"；{limits}；先架空验收" if self._service and not self._service.endswith("_CHECK")
            else "当前服务仅支持手动遥控；板端须以巡航模式启动。")
        self.gears.refresh()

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
        self._brake_supported = self._brake_pending = False
        self._service = ""
        self.gears.reset()
        self._board_stop_text = ""
        self._tuning_known = self._save_failed = False
        self._tuning_inflight = self._board_tuning = self._board_mode = None
        self._tuning_deadline = 0.0
        self._active_cruise = False
        self._seq = self._ack_seq = 0
        self._active_speed_test = False
        self._active_yaw_test = False
        self._yaw_stamp = 0.0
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
        self.gears.reset()
        self._clear_esc()
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] {reason}", flush=True)
        if self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED"):
            reason += "；观察连接已断开，板端巡航可能仍在运行"
        # 手动断开停车；自主巡航连接只影响观察。
        self._ready = self._arming = self._armed = self._disarming = False
        self._active_speed_test = False
        self._active_yaw_test = False
        self._yaw_stamp = 0.0
        self._clear_inputs()
        self._deadline = 0.0
        self.save_timer.stop(); self._tuning_inflight = None; self._tuning_deadline = 0.0
        self._tuning_known = False; self._board_mode = None
        self._pending_drives.clear()
        self.socket.abort()
        self._rx.clear()
        self._motor_pending = self._motor_stamp = 0.0
        self.motor_label.setText("板端PWM：未知（连接已断开）")
        self.status_label.setText(reason)
        if self.speed_test_dialog is not None:
            self.speed_test_dialog.status_label.setText("连接已断开；测试不会自动恢复，重连后需重新启动。")
        if self.yaw_test_dialog is not None:
            self.yaw_test_dialog.status_label.setText("连接已断开；测试不会自动恢复，重连后需重新启动。")
        self._refresh_controls()

    def _disconnected(self) -> None:
        self.gears.reset()
        self._clear_esc()
        if self._ready or self._deadline:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] 遥控连接由对端或网络断开", flush=True)
        self._ready = self._arming = self._armed = self._disarming = False
        self._active_speed_test = False
        self._active_yaw_test = False
        self._yaw_stamp = 0.0
        self._clear_inputs()
        self._deadline = 0.0
        self.save_timer.stop(); self._tuning_inflight = None; self._tuning_deadline = 0.0
        self._tuning_known = False; self._board_mode = None
        self._pending_drives.clear()
        self._motor_pending = self._motor_stamp = 0.0
        self.motor_label.setText("板端PWM：未知（连接已断开）")
        self.status_label.setText("观察连接已断开；板端巡航状态未知，可能仍在运行" if self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED") else "遥控连接已断开，已停用")
        if self.speed_test_dialog is not None:
            self.speed_test_dialog.status_label.setText("连接已断开；测试不会自动恢复，重连后需重新启动。")
        if self.yaw_test_dialog is not None:
            self.yaw_test_dialog.status_label.setText("连接已断开；测试不会自动恢复，重连后需重新启动。")
        self._refresh_controls()

    def _socket_error(self, _error: QAbstractSocket.SocketError) -> None:
        self._drop_connection("遥控连接异常，已停用：" + self.socket.errorString())

    def _write(self, line: str) -> bool:
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return False
        data = line.encode("ascii")
        limit = 512 if line.startswith("GEAR_SAVE ") else self.MAX_QUEUED_BYTES
        if self.socket.bytesToWrite() + len(data) > limit:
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
        if self._active_yaw_test:
            return (self.yaw_test_dialog is not None and self.yaw_test_dialog.isVisible()
                    and not self.yaw_test_dialog.isMinimized() and self._main_window.isVisible()
                    and not self._main_window.isMinimized())
        if self._active_speed_test:
            return (self.speed_test_dialog is not None and self.speed_test_dialog.isVisible()
                    and not self.speed_test_dialog.isMinimized())
        if self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED"):
            return True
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
        if self._esc_only:
            return
        if (self.mode_combo.currentIndex() == 1) != cruise or (cruise and not self._service.startswith("CONTROL_AUTO_SPEED")):
            return
        if self._armed or self._arming or self._cruise_after_sync:
            self.disarm("遥控已停用")
            return
        if not self._ready or self._disarming:
            return
        if cruise and self._uses_schedule() and not self._valid_tuning(self._tuning_values()):
            self.status_label.setText("当前巡航参数不合理，请检查速度、PID、限幅与偏差阈值")
            return
        if self._esc_test_active or self._esc_deadline:
            self.status_label.setText("请先停止电调测试并等待板端确认，再启动车轮")
            return
        if cruise and self.cruise_pressure_check.isChecked():
            if not self._esc_lead:
                self.status_label.setText("板端不支持负压预启动，请更新板端程序后再启动巡航")
                return
            if not self._esc_known:
                self.status_label.setText("请等待负压开启确认后再启动巡航")
                return
        if cruise and self._uses_schedule() and (not self._tuning_known or self._board_mode != 0):
            self.tuning_label.setText("请等待板端参数读回并确认已停车。")
            return
        if cruise and self._uses_schedule() and (self._tuning_dirty or self._tuning_inflight is not None or self.gears.pending):
            self._cruise_after_sync = True
            self._save_failed = False
            self.save_timer.stop()
            self.status_label.setText("正在同步当前参数，板端确认后启动巡航；不会保存到档位")
            self._refresh_controls()
            return
        self._active_cruise = cruise
        self._active_speed_test = False
        self.setFocus(Qt.OtherFocusReason)
        if not self._context_ok():
            self.status_label.setText("启用失败：请保持上位机在前台，并连接正在更新的实时图像")
            return
        self._clear_inputs()
        self._arming = True
        self._board_stop_text = ""
        self._deadline = time.monotonic() + self.HANDSHAKE_SECONDS
        self._requested_speed = (round(self.cruise_speed_spin.value() * 1000), round(self.turn_speed_spin.value() * 1000),
                               int(round(self.turn_kp_spin.value() * 100)),
                               self.left_limit_spin.value(), self.right_limit_spin.value(),
                               int(round(self.turn_kd_spin.value() * 1000)),
                               self.speed_kp_spin.value(), self.speed_ki_spin.value(), self.speed_kd_spin.value())
        speed, turn, kp100, left_limit, right_limit, kd1000, skp, ski, skd = self._requested_speed
        request = (f"ARM_SPEED {speed} {turn} {kp100} {left_limit} {right_limit} {kd1000} {skp} {ski} {skd}\n" if cruise else
                   f"ARM_MANUAL {left_limit} {right_limit}\n" if self._service else "ARM\n")
        if cruise and self._uses_schedule():
            self._requested_tuning = self._tuning_values()
            request = f"ARM_SAVED {self.gears.revision}\n" if self.gears.supported else "ARM_SAVED\n"
        if cruise and self._esc_supported:
            self._pending_cruise = request
            self._cruise_esc_target = (self.cruise_pressure_check.isChecked(),
                                       round(self.cruise_pressure_duty_spin.value() * 100))
            self._deadline = 0.0  # 先由电调确认超时保护，确认后才发送巡航命令。
            self._set_esc(*self._cruise_esc_target)
            self.status_label.setText("正在设置巡航负压，等待板端确认…")
        elif self._write(request):
            self.status_label.setText("正在启用，等待板端确认…")
        self._refresh_controls()

    def disarm(self, reason: str = "遥控已停用", force: bool = False, brake: bool = False) -> None:
        if brake and self._disarming:
            return
        self._brake_pending = brake and self._brake_supported
        self._pending_cruise = ""
        self._cruise_after_sync = False
        was_active = self._armed or self._arming or self._esc_test_active or (force and self._ready)
        self._esc_test_active = False
        if was_active:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] {reason}", flush=True)
        self._clear_inputs()
        if self._armed and not self._active_cruise and not self._brake_pending:
            # A zero command is queued immediately, followed by protocol disarm.
            self._send_drive()
        self._armed = self._arming = False
        if was_active and self._ready:
            self._disarming = True
            self._deadline = time.monotonic() + (self.BRAKE_TIMEOUT_SECONDS if self._brake_pending else self.ACK_TIMEOUT_SECONDS)
            self._write("BRAKE\n" if self._brake_pending else "DISARM\n")
        if was_active or self.socket.state() != QAbstractSocket.UnconnectedState:
            self.status_label.setText("正在制动，等待板端确认停稳…" if self._brake_pending else
                                      "旧板端不支持受控停车，已发送立即停用" if brake else reason)
        self._refresh_controls()

    def _send_drive(self) -> None:
        if not self._armed or (self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED")):
            return
        left, right = (wheel_pwm(self._keys | self._mouse_keys, self.power_spin.value())
                       if self.mode_combo.currentIndex() == 0 else (0, 0))
        self._seq += 1
        self._last_drive = time.monotonic()
        command = (f"TEST_KEEP {self._seq}\n" if self._active_speed_test or self._active_yaw_test else
                   f"CRUISE {self._seq}\n" if self._active_cruise else f"DRIVE {self._seq} {left} {right}\n")
        if self._write(command):
            self._pending_drives[self._seq] = self._last_drive
            if len(self._pending_drives) > 128:
                self._drop_connection("遥控待确认指令过多，已断开停车")
                return
            if self._active_speed_test or self._active_yaw_test:
                self.status_label.setText("独立控制环测试中；视觉不参与，关闭调试窗口或断连即停止")
                return
            speed, turn, kp100, _, _, kd1000, _, _, _ = self._requested_speed
            confirmation = f"已确认车速{speed / 1000:.3f}m/s · 转向速度差±{turn / 1000:.3f}m/s · KP{kp100 / 100:g} · KD{kd1000 / 1000:g}"
            self.status_label.setText((("巡航只联调 · 实际PWM=0 · " if self._service.endswith("_CHECK")
                else "巡航已启用 · ") + confirmation) if self._active_cruise
                else f"{'手动只联调 · 实际PWM=0 · ' if self._service.endswith('_CHECK') else '遥控已启用 · '}请求左轮 {left} / 右轮 {right} · 松键停车")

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
            if len(raw) > (512 if raw.startswith((b"GEARS ", b"GEAR_VALUES ")) else 128):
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
            if re.fullmatch(r"VH2 READY [0-9]+ [0-9]+ (?:CRUISE(?:_CHECK|_PWM(?:_CHECK)?|_TUNE(?:_CHECK)?)?|CONTROL(?:_CHECK)?)", line):
                self._drop_connection("板端不支持手动/巡航切换及PWM回传或KD调参，请更新main后重连")
                return
            if re.fullmatch(r"VH2 READY [0-9]+ [0-9]+ CONTROL_PD(?:_CHECK)?", line):
                self._drop_connection("板端仍是PWM巡航，请更新为编码器速度闭环版main")
                return
            match = re.fullmatch(r"VH2 READY ([0-9]{1,5}) ([0-9]{1,4})(?: (CONTROL_SPEED_PD|CONTROL_SPEED_PD_CHECK|CONTROL_AUTO_SPEED|CONTROL_AUTO_SPEED_CHECK|CONTROL_AUTO_SPEED_GS(?:_TEST(?:_YAW(?:_ANGLE)?)?)?(?:_CHECK)?))?( ESC(?:_ONLY|_LEAD)?)?( GEARS)?( BRAKE)?", line)
            if not match or not 1 <= int(match[1]) <= 10000 or not 100 <= int(match[2]) <= 300:
                self._drop_connection("不是兼容的遥控服务，请检查板端程序和端口")
                return
            self.power_spin.setMaximum(int(match[1]))
            self._service = match[3] or ""
            self.gears.supported = bool(match[5])
            self._brake_supported = bool(match[6])
            self._esc_only = match[4] == " ESC_ONLY"
            self._esc_lead = match[4] == " ESC_LEAD"
            if self._service:
                maximum = min(int(match[1]), 5000)
                self.left_limit_spin.setMaximum(maximum)
                self.right_limit_spin.setMaximum(maximum)
                self._motor_text = "板端PWM：等待回传"
                self.motor_label.setText(self._motor_text)
            elif self._esc_only:
                self.motor_label.setText("默认入口：两轮电机未初始化，不开放行驶控制")
            else:
                self.motor_label.setText("旧手动服务不提供板端PWM回传及独立限幅")
            self._ready = True
            self._deadline = 0.0
            self._esc_supported = bool(match[4])
            self._esc_known = False
            self._esc_deadline = now + 3 if self._esc_supported else 0.0
            self.esc_test_dialog.status_label.setText("负压：等待板端开关状态和范围…" if self._esc_supported
                                          else "负压：当前板端版本不支持")
            if self._uses_schedule():
                with QSignalBlocker(self.turn_kp_spin):
                    self.turn_kp_spin.setMinimum(0)
                if self._write("GET_GEARS\n" if self.gears.supported else "GET_TUNING\n"):
                    self._tuning_deadline = now + 5
                    if self.gears.supported:
                        self.gears.pending = "get"
                        self.gears.deadline = now + 5
                    self.tuning_label.setText("正在读取板端保存的完整控制参数…")
            self.status_label.setText("遥控已连接 · 未启用，点击“启用 WASD”后按住 WASD 行驶"
                                      if self.mode_combo.currentIndex() == 0 else
                                      "已连接 · 请确认模式，点击启动巡航")
            if self._esc_only:
                self.status_label.setText("已连接默认主程序 · 可开关负压和调整占空比 · 两轮电机禁用")
            self._refresh_controls()
            return
        if self.gears.supported and line.startswith(("GEARS ", "GEAR_VALUES ", "GEAR_ERROR ")):
            self.gears.receive(line)
            return
        if self._esc_supported and line.startswith(("ESC_PWM ", "ESC_ERROR ")):
            self._receive_esc(line)
            return
        pressure_wait = re.fullmatch(r"CRUISE_WAIT_PRESSURE ([0-9]{1,5})", line)
        if pressure_wait:
            if self._disarming:
                return
            delay_ms = int(pressure_wait[1])
            if not (self._arming and self._active_cruise and self._esc_lead
                    and self._esc_enabled and 1 <= delay_ms <= 10000):
                self._drop_connection("负压预启动状态异常，已断开")
                return
            self._deadline = now + delay_ms / 1000 + self.HANDSHAKE_SECONDS
            self.status_label.setText(f"负压预启动中，等待 {delay_ms/1000:g} 秒后启动巡航电机；空格可急停")
            self._refresh_controls()
            return
        if self._uses_schedule() and line.startswith(("TUNING ", "TUNING_SAVED ", "TUNING_ERROR ")):
            self._receive_tuning(line)
            return
        yaw_arm = re.fullmatch(r"ANGLE_TEST_ARMED (-?[0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,4}) ([0-9]{1,5})", line)
        if yaw_arm:
            if self._disarming:
                return
            if not (self._active_yaw_test and self._arming and tuple(map(int, yaw_arm.groups())) == self._requested_yaw
                    and self._context_ok()):
                self._drop_connection("角度保持测试确认与请求不一致，已断开停车")
                return
            self._arming = False; self._armed = True; self._deadline = 0.0
            self._last_ack = self._last_tick = now
            self._arm_first_seq = self._seq + 1
            self._pending_drives.clear()
            self.yaw_test_dialog.status_label.setText("板端已记录本次零位，持续保持目标角度；到位不归零，停止测试才解除。" +
                ("仅联调，实际PWM=0。" if self._service.endswith("_CHECK") else "动力已启用。"))
            self._send_drive(); self._refresh_controls()
            return
        yaw = re.fullmatch(r"YAW ([0-9]{1,18}) ([01]) (-?[0-9]{1,6}) (-?[0-9]{1,6})", line)
        if yaw and "_YAW" in self._service:
            seq, valid, target, measured = map(int, yaw.groups())
            if seq < self._motor_seq:
                return
            if seq != self._motor_seq or not self._motor_stamp or abs(target) > 72000 or abs(measured) > 200000:
                self._drop_connection("板端角速度反馈格式错误，已断开停车")
                return
            self._yaw_stamp = self._motor_stamp if valid else 0.0
            self._yaw_text = (f"角速度 °/s：目标 {target/100:+.2f} / 实测 {measured/100:+.2f}"
                              f" / 误差 {(target-measured)/100:+.2f}（目标上限±720°/s，右转为正）")
            self._refresh_controls()
            return
        angle = re.fullmatch(r"ANGLE ([0-9]{1,18}) ([01]) (-?[0-9]{1,5}) (-?[0-9]{1,18})", line)
        if angle and "_ANGLE" in self._service:
            seq, valid, target, measured = map(int, angle.groups())
            if seq < self._motor_seq:
                return
            if seq != self._motor_seq or not self._motor_stamp or abs(target) > 36000:
                self._drop_connection("板端角度反馈格式错误，已断开停车")
                return
            self._angle_stamp = self._motor_stamp if valid else 0.0
            self._angle_text = f"相对转角 °：目标 {target/100:+.2f} / 已转 {measured/100:+.2f} / 剩余 {(target-measured)/100:+.2f}"
            self._refresh_controls()
            return
        test_arm = re.fullmatch(r"SPEED_TEST_ARMED " + " ".join([r"([0-9]{1,6})"] * 4), line)
        if test_arm:
            if self._disarming:
                return
            values = tuple(map(int, test_arm.groups()))
            if not (self._active_speed_test and self._arming and values == self._requested_test and self._context_ok()):
                self._drop_connection("速度环测试确认与请求不一致，已断开停车")
                return
            self._arming = False; self._armed = True; self._deadline = 0.0
            self._last_ack = self._last_tick = now
            self._arm_first_seq = self._seq + 1
            self._pending_drives.clear()
            for spin, value in zip((self.speed_kp_spin, self.speed_ki_spin, self.speed_kd_spin), values[1:]):
                with QSignalBlocker(spin): spin.setValue(value)
            self._tuning_dirty = self._tuning_values() != self._board_tuning
            self._draft_board = self._endpoint()
            self._cache_tuning()
            self.speed_test_dialog.status_label.setText(
                f"板端已确认目标{values[0]/1000:.3f}m/s，PID={values[1:]}；PID将在停止测试后保存到小车。")
            self._send_drive(); self._refresh_controls()
            return
        motor = re.fullmatch(r"MOTOR ([0-9]{1,18}) (-?[0-9]{1,5}) (-?[0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,5}) ([012345]) ([01]) ([0-9]{1,9}) (-?[0-9]{1,5}) (-?[0-9]{1,5}) (-?[0-9]{1,5}) (-?[0-9]{1,5})", line)
        if motor and self._service:
            seq, left, right, lcap, rcap, mode, powered, age, lt, rt, lm, rm = map(int, motor.groups())
            if seq < self._motor_seq:
                return # 迟到的旧查询不能刷新显示时效。
            cap = self.left_limit_spin.maximum()
            if (seq != self._motor_seq or not self._motor_pending or not (1 <= lcap <= cap and 1 <= rcap <= cap) or
                    abs(left) > lcap or abs(right) > rcap or max(abs(lt), abs(rt), abs(lm), abs(rm)) > 7000 or
                    powered != int(not self._service.endswith("_CHECK")) or (not powered and (left or right))
                    or mode == 3 and not self._active_speed_test or mode == 4 and not self._active_yaw_test):
                self._drop_connection("板端PWM回传异常，已断开停车")
                return
            self._motor_pending = 0.0
            if self._service.startswith("CONTROL_AUTO_SPEED") and not (self._arming or self._disarming):
                if mode == 2:
                    self._board_stop_text = ""
                    self._active_cruise = self._armed = True
                    with QSignalBlocker(self.mode_combo):
                        self.mode_combo.setCurrentIndex(1)
                    self.status_label.setText("板端自主巡航中；上位机仅观察，网络延迟不参与控制")
                elif self._active_cruise:
                    self._armed = False
                    self.status_label.setText(self._board_stop_text or "板端已停止巡航（尚未收到具体原因）；恢复有效数据后需手动启动")
                elif self._active_speed_test and mode == 0:
                    self._active_speed_test = self._armed = False
                    self.speed_test_dialog.status_label.setText("板端速度环测试已停止；重新启动才输出。")
                elif self._active_yaw_test and mode == 0:
                    self._active_yaw_test = self._armed = False
                    self.yaw_test_dialog.status_label.setText("板端角度保持已停止；重新启动才建立新零位。")
                self._refresh_controls()
            self._motor_stamp = now - min(age / 1000.0 + now - self._motor_pending_at, 999)
            self._board_mode = mode
            self._motor_text = f"板端指令PWM：左 {left:+d} / 右 {right:+d} · " + ("停车", "手动", "巡航", "独立速度环", "转向测试", "制动中")[mode]
            self._motor_text += f"\n轮速m/s：目标左{lt / 1000:+.3f}/右{rt / 1000:+.3f} · 实测左{lm / 1000:+.3f}/右{rm / 1000:+.3f}"
            if not powered:
                self._motor_text += " · 只联调（实际PWM=0）"
            self.motor_label.setText(self._motor_text + ("（数据过期）" if age > 500 else ""))
            self._schedule_tuning_save()
            self._refresh_controls()
            return
        cruise_arm = re.fullmatch(r"SPEED_ARMED ([0-9]{1,5}) ([0-9]{1,5}) (-?[0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,5}) ([0-9]{1,6}) ([0-9]{1,6}) ([0-9]{1,5})", line)
        schedule_arm = re.fullmatch(r"SCHEDULE_ARMED 2 " + " ".join([r"([0-9]{1,6})"] * 13), line)
        manual_arm = re.fullmatch(r"MANUAL_ARMED ([0-9]{1,5}) ([0-9]{1,5})", line)
        if line == "ARMED" or cruise_arm or schedule_arm or manual_arm:
            if self._disarming:
                return  # DISARM is already queued behind an in-flight ARM.
            if (not self._arming or bool(cruise_arm or schedule_arm) != self._active_cruise or
                    (cruise_arm and tuple(map(int, cruise_arm.groups())) != self._requested_speed) or
                    (schedule_arm and (not self._uses_schedule() or tuple(map(int, schedule_arm.groups())) != self._requested_tuning)) or
                    (manual_arm and (not self._service or tuple(map(int, manual_arm.groups())) != self._requested_speed[3:5])) or
                    (line == "ARMED" and bool(self._service))):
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
            if self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED"):
                self.status_label.setText("板端自主巡航已启动；上位机仅观察，网络延迟不参与控制")
            self._refresh_controls()
        elif line == "STOPPING" and self._brake_supported:
            self._armed = self._arming = False
            self._disarming = self._brake_pending = True
            if not self._deadline:
                self._deadline = now + self.BRAKE_TIMEOUT_SECONDS
            self.status_label.setText("正在制动，等待两轮停稳后失能…")
            self._refresh_controls()
        elif line == "DISARMED":
            if self._brake_pending:
                self.status_label.setText("板端已完成停车流程并停用；请重新启用")
            self._brake_pending = False
            self._pending_cruise = ""
            self._esc_test_active = False
            if self._active_yaw_test and self.yaw_test_dialog is not None:
                self.yaw_test_dialog.status_label.setText("板端已确认停止角度保持、PWM清零；巡航保存参数未改变。")
            if self._active_speed_test and self.speed_test_dialog is not None:
                self.speed_test_dialog.status_label.setText("板端已确认停止测试、PWM清零；PID等待停车后自动保存。")
            self._armed = self._arming = self._disarming = False
            self._active_speed_test = False
            self._active_yaw_test = False
            self._deadline = 0.0
            self._pending_drives.clear()
            self._clear_inputs()
            self._board_mode = 0; self._save_failed = False
            self._schedule_tuning_save()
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
            self._brake_pending = False
            self._pending_cruise = ""
            self._esc_test_active = False
            self._armed = self._arming = self._disarming = False
            self._active_speed_test = False
            self._active_yaw_test = False
            self._deadline = 0.0
            self._pending_drives.clear()
            self._clear_inputs()
            detail = {"timeout": "控制指令超时", "camera": "板端图像超时",
                      "disarmed": "巡航已停用" if self._active_cruise else "遥控已停用",
                      "vision": "视觉无效或过期",
                      "imu": "IMU无效或过期", "encoder": "编码器异常",
                      "period": "控制周期超限", "stop_timeout": "制动超时，已撤销输出，未确认停稳", "control_io": "控制设备读取失败",
                      "control_not_ready": "控制尚未就绪", "gyro_direction": "Z轴方向未确认",
                      "config": "控制参数非法", "pressure": "负压已关闭，预启动已取消",
                      "gear_unsaved": "板端仍使用旧的档位启动规则，请更新板端程序",
                      "gear_changed": "确认后参数或保存目标已变化，请重新确认"}.get(line[8:], line[8:])
            stopped_text = "板端已撤销输出" if line == "STOPPED stop_timeout" else "板端已停车"
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [teleop] {stopped_text}：{detail}", flush=True)
            self._board_stop_text = f"{stopped_text}：{detail}；请检查后重新启用"
            self.status_label.setText(self._board_stop_text)
            if self.speed_test_dialog is not None:
                self.speed_test_dialog.status_label.setText(self.status_label.text())
            if self.yaw_test_dialog is not None:
                self.yaw_test_dialog.status_label.setText(self.status_label.text())
            self._refresh_controls()
        else:
            self._drop_connection("板端遥控错误，已断开停车：" + line)

    def _tick(self) -> None:
        self.gears.poll(time.monotonic())
        now = time.monotonic()
        gap = now - self._last_tick
        self._last_tick = now
        self._refresh_yaw_feedback()
        if self._esc_deadline and now > self._esc_deadline:
            self._drop_connection("电调PWM读写超时，未确认输出；已断开连接")
            return
        if self._tuning_deadline and now > self._tuning_deadline:
            self.tuning_label.setText("板端参数读写超时，未确认保存；重连后重新核对。")
            self._drop_connection("板端参数读写超时")
            return
        if self._deadline and now > self._deadline:
            self._drop_connection("遥控握手或停用确认超时，已断开")
            return
        if self._cruise_after_sync:
            if self._save_failed or not self._valid_tuning(self._tuning_values()):
                self._cruise_after_sync = False
                self.status_label.setText("参数未通过确认，已取消启动；请核对后重试")
                self._refresh_controls()
            elif not self.gears.pending and self._tuning_inflight is None:
                if self._tuning_dirty:
                    self._save_tuning()
                else:
                    self._cruise_after_sync = False
                    self._toggle_arm(True)
        if self._ready and self._service:
            if self._motor_pending and now - self._motor_pending > 0.5:
                self._motor_pending = 0.0
                if not self._motor_stamp:
                    self.motor_label.setText("板端PWM：尚未收到（数据过期）")
            if self._motor_stamp and now - self._motor_stamp > 0.5:
                self.motor_label.setText(self._motor_text + "（数据过期）")
                if self.speed_test_dialog is not None:
                    self.speed_test_dialog.motor_label.setText(self.motor_label.text())
            if self.yaw_test_dialog is not None:
                self.yaw_test_dialog.motor_label.setText(self.motor_label.text())
            if not self._motor_pending and now - self._motor_query_at >= 0.1:
                self._motor_seq += 1
                query = "GET_MOTOR_ANGLE" if "_ANGLE" in self._service else "GET_MOTOR_YAW" if "_YAW" in self._service else "GET_MOTOR"
                if self._write(f"{query} {self._motor_seq}\n"):
                    self._motor_pending = self._motor_query_at = now
                    self._motor_pending_at = now
        if self._armed or self._arming:
            if not self._context_ok():
                self.disarm("当前实时画面超过1秒未更新，遥控已停用"
                            if not self._can_drive() else
                            "窗口失焦、面板不可见或正在编辑，遥控已停用")
                return
        if self._armed and not (self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED")):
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
        if self._closed:
            return False
        kind = event.type()
        # 按键停车独立于两轮ARM状态，覆盖仅开负压及尚未收到开启确认的情况。
        if self._ready and kind in (QEvent.KeyPress, QEvent.KeyRelease) and event.key() in (Qt.Key_Space, Qt.Key_Escape):
            if kind == QEvent.KeyPress and not event.isAutoRepeat():
                self.disarm("已请求停车，请重新启用", force=True, brake=True)
            return True  # 松键也拦截，避免焦点开关在急停后被空格重新勾选。
        if self._esc_test_active and kind in (QEvent.Close, QEvent.Hide, QEvent.WindowStateChange) and watched in (self._main_window, self.esc_test_dialog):
            if kind != QEvent.WindowStateChange or watched.isMinimized():
                self.disarm("电调测试窗口已关闭、隐藏或最小化", force=True)
        if not (self._armed or self._arming):
            return False
        if self._active_speed_test or self._active_yaw_test:
            if not self._disarming and kind in (QEvent.Close, QEvent.Hide, QEvent.WindowStateChange) and watched in (self._main_window, self.speed_test_dialog, self.yaw_test_dialog):
                if kind != QEvent.WindowStateChange or watched.isMinimized():
                    self.disarm("调试窗口已关闭、隐藏或最小化", force=True)
            return False # 允许编辑目标与PID，不走手动遥控的焦点/视觉门控。
        if kind in (QEvent.KeyPress, QEvent.KeyRelease):
            key = event.key()
            if self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED"):
                return False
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
        elif self._active_cruise and self._service.startswith("CONTROL_AUTO_SPEED"):
            return False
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
