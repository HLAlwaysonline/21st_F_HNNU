"""角速度测试入口；设定值发给板端，上位机不运行控制环。"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


class YawLoopDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("独立角速度环调试")
        self.setWindowFlag(Qt.Window, True)
        layout = QVBoxLayout(self)
        note = QLabel("板端固定前进速度为0，关闭视觉影响和分段KP；沿用已保存的速度PID及限幅。\n"
                      "先确认轮速与方向，再在可正常滚动的地面小幅转动车身，观察是否抵抗旋转。\n"
                      "零目标只要求停止旋转，不会回到原朝向。避免轮胎、传动部件；振荡先回退KP。")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(-360, 360)
        self.target_spin.setDecimals(2); self.target_spin.setSingleStep(1)
        self.target_spin.setFixedWidth(110)
        self.target_spin.setToolTip("右转为正；从零和小幅目标开始，板端仍执行已保存的角速度及轮速限幅。")
        form.addRow("目标角速度（±360°/s）", self.target_spin)
        self.kp_spin, self.kd_spin = QDoubleSpinBox(), QDoubleSpinBox()
        self.kp_spin.setToolTip("毫米/秒/(度/秒)，从0开始小步增加；速度环参数保持板端保存值。")
        self.kd_spin.setToolTip("毫米/秒/(度/秒²)，初始0；D会放大噪声和目标跳变，先调P再少量调D。")
        for title, spin, maximum, decimals, step in (
                ("固定KP", self.kp_spin, 150, 2, 0.1), ("KD（初始0）", self.kd_spin, 50, 3, 0.001)):
            spin.setRange(0, maximum); spin.setDecimals(decimals); spin.setSingleStep(step)
            spin.setFixedWidth(110)
            form.addRow(title, spin)
        layout.addLayout(form)
        targets = QHBoxLayout()
        for text, value in (("目标归零", 0), ("目标 +20°/s", 20), ("目标 −20°/s", -20)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, target=value: self.target_spin.setValue(target))
            targets.addWidget(button)
        layout.addLayout(targets)
        self.fixed_label = QLabel()
        self.fixed_label.setWordWrap(True); layout.addWidget(self.fixed_label)
        self.yaw_label = QLabel("角速度 °/s：目标 — / 实测 —")
        layout.addWidget(self.yaw_label)
        self.motor_label = QLabel("轮速 / PWM：等待板端反馈")
        self.motor_label.setWordWrap(True); layout.addWidget(self.motor_label)
        self.status_label = QLabel("打开不启动；修改目标/KP/KD后点击启动/应用。测试参数不覆盖巡航保存值。")
        self.status_label.setWordWrap(True); layout.addWidget(self.status_label)
        layout.addWidget(QLabel("反馈约10次/秒，仅用于趋势观察；不能据此判断毫秒级振荡和准确超调。"))
        buttons = QHBoxLayout()
        self.apply_button = QPushButton("启动 / 应用测试参数")
        self.apply_button.clicked.connect(lambda: panel.start_yaw_test(self.values()))
        self.stop_button = QPushButton("停止测试 / PWM清零")
        self.stop_button.clicked.connect(lambda: panel.disarm("角速度测试已停止", force=True))
        buttons.addWidget(self.apply_button); buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)
        self.resize(660, 440)

    def values(self):
        return (round(self.target_spin.value() * 100), round(self.kp_spin.value() * 100), round(self.kd_spin.value() * 1000))

    def closeEvent(self, event):
        if self.panel._active_yaw_test and not self.panel._disarming:
            self.panel.disarm("角速度调试窗口已关闭", force=True)
        super().closeEvent(event)

    def hideEvent(self, event):
        if self.panel._active_yaw_test and not self.panel._disarming:
            self.panel.disarm("角速度调试窗口已隐藏", force=True)
        super().hideEvent(event)
