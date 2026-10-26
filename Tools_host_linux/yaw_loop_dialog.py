"""相对角度保持入口；上位机只发送目标，积分和控制均在板端。"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


class YawLoopDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("相对角度保持测试")
        self.setWindowFlag(Qt.Window, True)
        layout = QVBoxLayout(self)
        note = QLabel("板端接收启动指令时记录零位；输入相对转角，右正左负。\n"
                      "角度误差→目标角速度→现有角速度PD→双轮速度环，前进速度为0，视觉不参与。\n"
                      "0°保持启动时的朝向；被拨动后回到目标角度，到位后继续保持，停止测试才解除。\n"
                      "转角由板端陀螺仪积分估计，长期会漂移，不是绝对朝向。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(-360, 360)
        self.target_spin.setDecimals(2); self.target_spin.setSingleStep(1)
        self.target_spin.setFixedWidth(110)
        self.target_spin.setToolTip("目标0°保持本次启动的朝向；到位不重新归零。正值右转、负值左转，先小角度检查方向。")
        form.addRow("相对转角（°）", self.target_spin)
        self.angle_kp_spin, self.rate_limit_spin = QDoubleSpinBox(), QDoubleSpinBox()
        self.angle_kp_spin.setRange(0.01, 20); self.angle_kp_spin.setDecimals(2)
        self.angle_kp_spin.setValue(1); self.angle_kp_spin.setSingleStep(0.1)
        self.rate_limit_spin.setRange(1, 720); self.rate_limit_spin.setDecimals(2)
        self.rate_limit_spin.setValue(20); self.rate_limit_spin.setSingleStep(5)
        for title, spin in (("角度外环P（1/s）", self.angle_kp_spin), ("最大角速度（°/s）", self.rate_limit_spin)):
            spin.setFixedWidth(110); form.addRow(title, spin)
        self.angle_kp_spin.setToolTip("角度误差乘此值生成目标角速度，接近目标时自动减小；1只是待标定初值。")
        self.rate_limit_spin.setToolTip("转动快慢的上限，同时受板端已保存上限约束；20是小幅测试初值。")
        self.kp_spin, self.kd_spin = QDoubleSpinBox(), QDoubleSpinBox()
        self.kp_spin.setToolTip("毫米/秒/(度/秒)，初始取当前小偏差P；角度保持要求大于0。测试修改不覆盖巡航保存值。")
        self.kd_spin.setToolTip("毫米/秒/(度/秒²)，初始0；D会放大噪声和目标跳变，先调P再少量调D。")
        for title, spin, maximum, decimals, step in (
                ("角速度KP", self.kp_spin, 150, 2, 0.1), ("角速度KD", self.kd_spin, 50, 3, 0.001)):
            spin.setRange(0, maximum); spin.setDecimals(decimals); spin.setSingleStep(step)
            spin.setFixedWidth(110)
            form.addRow(title, spin)
        self.kp_spin.setValue(panel.turn_kp_spin.value())
        self.kd_spin.setValue(panel.turn_kd_spin.value())
        layout.addLayout(form)
        targets = QHBoxLayout()
        self.target_buttons = []
        for text, value in (("保持初始朝向（0°）", 0), ("右转并保持90°", 90), ("左转并保持90°", -90)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, target=value: self.target_spin.setValue(target))
            self.target_buttons.append(button)
            targets.addWidget(button)
        layout.addLayout(targets)
        self.fixed_label = QLabel()
        self.fixed_label.setWordWrap(True); layout.addWidget(self.fixed_label)
        self.yaw_label = QLabel("角速度 °/s：目标 — / 实测 —")
        layout.addWidget(self.yaw_label)
        self.angle_label = QLabel("相对转角 °：目标 — / 已转 — / 剩余 —")
        self.angle_label.setWordWrap(True); layout.addWidget(self.angle_label)
        self.motor_label = QLabel("轮速 / PWM：等待板端反馈")
        self.motor_label.setWordWrap(True); layout.addWidget(self.motor_label)
        self.status_label = QLabel("打开不启动；每次停车后启动，才以当前朝向重新归零。测试参数不覆盖巡航保存值。")
        self.status_label.setWordWrap(True); layout.addWidget(self.status_label)
        layout.addWidget(QLabel("反馈约10次/秒，仅用于趋势观察；不能据此判断毫秒级振荡和准确超调。"))
        buttons = QHBoxLayout()
        self.apply_button = QPushButton("以当前朝向归零并启动")
        self.apply_button.clicked.connect(lambda: panel.start_yaw_test(self.values()))
        self.stop_button = QPushButton("停止测试 / PWM清零")
        self.stop_button.clicked.connect(lambda: panel.disarm("角度保持已停止", force=True))
        buttons.addWidget(self.apply_button); buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)
        self.resize(660, 440)

    def values(self):
        return (round(self.target_spin.value() * 100), round(self.kp_spin.value() * 100),
                round(self.kd_spin.value() * 1000), round(self.angle_kp_spin.value() * 100),
                round(self.rate_limit_spin.value() * 100))

    def closeEvent(self, event):
        if self.panel._active_yaw_test and not self.panel._disarming:
            self.panel.disarm("角度保持窗口已关闭", force=True)
        super().closeEvent(event)

    def hideEvent(self, event):
        if self.panel._active_yaw_test and not self.panel._disarming:
            self.panel.disarm("角度保持窗口已隐藏", force=True)
        super().hideEvent(event)
