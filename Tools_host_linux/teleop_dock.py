"""Teleop controls below the preview, within the main window."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from teleop_panel import TeleopPanel


class TeleopDock(QFrame):
    def __init__(self, parent, can_drive):
        super().__init__(parent)
        self.setObjectName("teleopDock")
        self.setStyleSheet("QFrame#teleopDock { border:1px solid #6a9bc3; border-radius:7px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(3)
        header = QHBoxLayout()
        header.addWidget(QLabel("小车遥控"), 1)
        self.close_button = QPushButton("收起控制面板")
        self.close_button.setToolTip("手动遥控收起即停车；自主巡航收起后继续由板端运行")
        self.close_button.setFocusPolicy(Qt.NoFocus)
        self.close_button.clicked.connect(self.hide_controls)
        header.addWidget(self.close_button)
        layout.addLayout(header)
        self.panel = TeleopPanel(self, can_drive)
        layout.addWidget(self.panel)
        self.hide()

    def show_controls(self, source):
        self.panel.suggest_host(source)
        self.show()
        self.panel.setFocus(Qt.OtherFocusReason)

    def hide_controls(self):
        self.panel.context_lost("遥控面板已收起，请重新启用")
        self.hide()
