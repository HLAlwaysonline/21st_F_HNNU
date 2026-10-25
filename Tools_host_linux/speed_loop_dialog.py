"""独立轮速调试窗口；复用主面板连接，不读取视觉误差。"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout


class SpeedLoopDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("独立速度环调试")
        self.setWindowFlag(Qt.Window, True)
        layout = QVBoxLayout(self)
        note = QLabel("两轮使用相同目标速度、各自闭环。视觉与陀螺仪不参与计算。\n首次测试请架起驱动轮；零速是轮速闭环，不是位置锁定。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(0, 7)
        self.target_spin.setDecimals(3)
        self.target_spin.setSingleStep(0.05)
        self.target_spin.setValue(panel._test_target_mps)
        form.addRow("目标速度（m/s，允许0）", self.target_spin)
        self.pid_spins = []
        row = QHBoxLayout()
        for name, source, maximum in zip(("KP", "KI", "KD"),
                (panel.speed_kp_spin, panel.speed_ki_spin, panel.speed_kd_spin), (100000, 100000, 10000)):
            spin = QSpinBox()
            spin.setRange(0, maximum)
            spin.setValue(source.value())
            self.pid_spins.append(spin)
            row.addWidget(QLabel(name)); row.addWidget(spin)
        form.addRow("速度环PID", row)
        layout.addLayout(form)
        self.motor_label = QLabel("PWM：等待板端反馈")
        self.motor_label.setWordWrap(True)
        layout.addWidget(self.motor_label)
        self.status_label = QLabel("修改后点击启动/应用；关闭窗口或断连即停止测试。")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        buttons = QHBoxLayout()
        self.apply_button = QPushButton("启动 / 应用参数")
        self.apply_button.clicked.connect(lambda: panel.start_speed_test(self.values()))
        self.stop_button = QPushButton("停止测试 / PWM清零")
        self.stop_button.clicked.connect(lambda: panel.disarm("速度环测试已停止", force=True))
        buttons.addWidget(self.apply_button); buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)
        self.resize(640, 270)

    def values(self):
        return (round(self.target_spin.value() * 1000), *(spin.value() for spin in self.pid_spins))

    def closeEvent(self, event):
        if self.panel._active_speed_test and not self.panel._disarming:
            self.panel.disarm("速度环调试窗口已关闭", force=True)
        super().closeEvent(event)

    def hideEvent(self, event):
        if self.panel._active_speed_test and not self.panel._disarming:
            self.panel.disarm("速度环调试窗口已隐藏", force=True)
        super().hideEvent(event)
