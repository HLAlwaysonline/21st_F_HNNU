"""电调独立测试窗口，复用主面板的连接和急停。"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QLabel, QPushButton, QVBoxLayout


class EscPwmDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.setWindowTitle("电调独立测试")
        self.setWindowFlag(Qt.Window, True)
        layout = QVBoxLayout(self)
        note = QLabel("仅测试 IO66 电调输出，两轮电机保持停止。\n开启默认6%；关闭窗口、断连或按空格 / Esc 即停止测试。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.enable_check = QCheckBox("开启电调测试")
        self.enable_check.clicked.connect(panel._apply_esc)
        layout.addWidget(self.enable_check)
        self.duty_spin = QDoubleSpinBox()
        self.duty_spin.setRange(5, 10)  # 连接后以板端公布范围为准。
        self.duty_spin.setDecimals(2)
        self.duty_spin.setSingleStep(0.1)
        self.duty_spin.setValue(6)
        self.duty_spin.setSuffix(" %")
        form = QFormLayout()
        form.addRow("测试占空比", self.duty_spin)
        layout.addLayout(form)
        self.apply_button = QPushButton("应用测试占空比")
        self.apply_button.clicked.connect(panel._apply_esc)
        layout.addWidget(self.apply_button)
        self.status_label = QLabel("电调：未连接；启动默认关闭，开启默认6%")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.stop_button = QPushButton("停止电调测试")
        self.stop_button.clicked.connect(lambda: panel.disarm("电调测试已停止", force=True))
        layout.addWidget(self.stop_button)
        self.resize(540, 270)
