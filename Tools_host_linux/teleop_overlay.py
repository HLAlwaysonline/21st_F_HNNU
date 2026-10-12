"""Draggable child overlay for teleop; stays inside the preview surface."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout

from teleop_panel import TeleopPanel


class TeleopOverlay(QFrame):
    def __init__(self, surface, can_drive):
        super().__init__(surface)
        self.setObjectName("teleopOverlay")
        self.setStyleSheet("QFrame#teleopOverlay { background:#f4f7fa; border:2px solid #6a9bc3; border-radius:7px; }")
        self._drag_origin = None
        self._placed = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)
        header = QHBoxLayout()
        self.title = QLabel("小车遥控 · 拖动标题移动")
        self.title.setCursor(Qt.SizeAllCursor)
        self.title.installEventFilter(self)
        header.addWidget(self.title, 1)
        self.close_button = QPushButton("关闭并停车")
        self.close_button.setFocusPolicy(Qt.NoFocus)
        self.close_button.clicked.connect(self.hide_controls)
        header.addWidget(self.close_button)
        layout.addLayout(header)
        self.panel = TeleopPanel(self, can_drive, compact=True)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.panel)
        layout.addWidget(scroll)
        surface.installEventFilter(self)
        self.hide()

    def set_surface(self, surface):
        if surface is self.parentWidget():
            return
        self.hide_controls()
        self.parentWidget().removeEventFilter(self)
        self.setParent(surface)
        surface.installEventFilter(self)
        self._placed = False

    def show_controls(self, source):
        self.panel.suggest_host(source)
        self._fit()
        self.show()
        self.raise_()
        self.panel.setFocus(Qt.OtherFocusReason)

    def hide_controls(self):
        self.panel.disarm("遥控面板已关闭，请重新启用")
        self._drag_origin = None
        self.hide()

    def _fit(self):
        surface = self.parentWidget()
        self.resize(min(470, max(1, surface.width() - 16)),
                    min(310, max(1, surface.height() - 16)))
        if not self._placed:
            self.move(8, max(0, surface.height() - self.height() - 8))
            self._placed = True
        self._move_inside(self.pos())

    def _move_inside(self, point):
        surface = self.parentWidget()
        self.move(max(0, min(point.x(), surface.width() - self.width())),
                  max(0, min(point.y(), surface.height() - self.height())))

    def eventFilter(self, watched, event):
        if watched is self.parentWidget():
            if event.type() == QEvent.Resize and self.isVisible():
                self._fit()
            elif event.type() == QEvent.Hide:
                self.hide_controls()
        elif watched is self.title:
            if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                self.panel.disarm("正在移动面板，遥控已停用")
                self._drag_origin = event.globalPosition().toPoint() - self.pos()
                return True
            if event.type() == QEvent.MouseMove and self._drag_origin is not None:
                self._move_inside(event.globalPosition().toPoint() - self._drag_origin)
                return True
            if event.type() == QEvent.MouseButtonRelease:
                self._drag_origin = None
        return super().eventFilter(watched, event)
