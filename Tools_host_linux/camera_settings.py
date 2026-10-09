"""Live controls for a local Linux V4L2 camera."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from camera_controls import (
    AUTO_GAIN,
    AUTO_WHITE_BALANCE,
    BRIGHTNESS,
    CameraControls,
    ControlInfo,
    EXPOSURE_MODE,
    EXPOSURE_TIME,
    GAIN,
    TYPE_BOOLEAN,
    TYPE_INTEGER,
    TYPE_MENU,
    WHITE_BALANCE_TEMPERATURE,
)


MAIN_CONTROLS = {
    EXPOSURE_MODE, EXPOSURE_TIME, AUTO_GAIN, GAIN, BRIGHTNESS,
    AUTO_WHITE_BALANCE, WHITE_BALANCE_TEMPERATURE,
}


class CameraSettingsDialog(QDialog):
    def __init__(self, device_path: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("USB 摄像头设置")
        self.resize(590, 600)
        self.controls = CameraControls(device_path)
        self.widgets: dict[int, QWidget] = {}
        self.sliders: dict[int, QSlider] = {}
        self.pending: dict[int, int] = {}
        self.timers: dict[int, QTimer] = {}

        layout = QVBoxLayout(self)
        intro = QLabel(
            f"当前设备：{device_path}\n"
            "这些是摄像头硬件控制，修改后立即影响预览。自动曝光开启时需先切换到手动，才能调曝光值。"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        main_group = QGroupBox("曝光与亮度")
        main_form = QFormLayout(main_group)
        other_group = QGroupBox("其他设备控制")
        other_form = QFormLayout(other_group)
        content_layout.addWidget(main_group)
        content_layout.addWidget(other_group)
        content_layout.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        try:
            available = self.controls.list_controls()
        except OSError:
            self.controls.close()
            raise
        if not available:
            content_layout.addWidget(QLabel("此设备没有提供可调的 V4L2 控制项。"))
        for info in available:
            editor = self._make_editor(info)
            form = main_form if info.id in MAIN_CONTROLS else other_form
            form.addRow(info.label, editor)
        other_group.setVisible(other_form.rowCount() > 0)

        note = QLabel("数值范围由当前摄像头提供。拔插摄像头或移到开发板后，设备设置可能恢复默认值。")
        note.setWordWrap(True)
        layout.addWidget(note)
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.accept)
        layout.addWidget(close_button, alignment=Qt.AlignRight)
        self.refresh()

    def _make_editor(self, info: ControlInfo) -> QWidget:
        if info.kind == TYPE_MENU:
            editor = QComboBox()
            for value, label in info.menu:
                editor.addItem(label, value)
            editor.currentIndexChanged.connect(
                lambda _, control_id=info.id: self._menu_changed(control_id)
            )
        elif info.kind == TYPE_BOOLEAN:
            editor = QCheckBox("开启")
            editor.toggled.connect(
                lambda checked, control_id=info.id: self._apply(control_id, int(checked))
            )
        elif info.kind == TYPE_INTEGER:
            row = QWidget()
            horizontal = QHBoxLayout(row)
            horizontal.setContentsMargins(0, 0, 0, 0)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(info.minimum, info.maximum)
            slider.setSingleStep(info.step)
            spin = QSpinBox()
            spin.setRange(info.minimum, info.maximum)
            spin.setSingleStep(info.step)
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            spin.valueChanged.connect(
                lambda value, control_id=info.id: self._queue_value(control_id, value)
            )
            horizontal.addWidget(slider, 1)
            horizontal.addWidget(spin)
            self.sliders[info.id] = slider
            editor = spin
            container = row
        else:
            raise ValueError(f"不支持的摄像头控制类型：{info.kind}")
        self.widgets[info.id] = editor
        return container if info.kind == TYPE_INTEGER else editor

    def _menu_changed(self, control_id: int) -> None:
        editor = self.widgets[control_id]
        if isinstance(editor, QComboBox):
            value = editor.currentData()
            if value is not None:
                self._apply(control_id, int(value))

    def _queue_value(self, control_id: int, value: int) -> None:
        self.pending[control_id] = value
        if control_id not in self.timers:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda control_id=control_id: self._flush_value(control_id))
            self.timers[control_id] = timer
        self.timers[control_id].start(90)

    def _flush_value(self, control_id: int) -> None:
        if control_id in self.pending:
            self._apply(control_id, self.pending.pop(control_id))

    def _apply(self, control_id: int, value: int) -> None:
        try:
            self.controls.set(control_id, value)
        except OSError as exc:
            QMessageBox.warning(self, "摄像头设置", f"设置失败：{exc}")
        try:
            self.refresh()
        except OSError as exc:
            QMessageBox.warning(self, "摄像头设置", f"读取设备失败：{exc}")

    def refresh(self) -> None:
        for info in self.controls.list_controls():
            editor = self.widgets.get(info.id)
            if editor is None:
                continue
            editor.setEnabled(info.writable)
            if info.id in self.sliders:
                self.sliders[info.id].setEnabled(info.writable)
            if info.id == EXPOSURE_TIME and not info.writable:
                editor.setToolTip("先将曝光模式切换为手动")
            elif info.id == WHITE_BALANCE_TEMPERATURE and not info.writable:
                editor.setToolTip("先关闭自动白平衡")
            else:
                editor.setToolTip("")
            if info.value is None:
                continue
            with QSignalBlocker(editor):
                if isinstance(editor, QComboBox):
                    index = editor.findData(info.value)
                    if index >= 0:
                        editor.setCurrentIndex(index)
                elif isinstance(editor, QCheckBox):
                    editor.setChecked(bool(info.value))
                elif isinstance(editor, QSpinBox):
                    editor.setValue(info.value)
            if info.id in self.sliders:
                with QSignalBlocker(self.sliders[info.id]):
                    self.sliders[info.id].setValue(info.value)

    def done(self, result: int) -> None:
        for timer in self.timers.values():
            timer.stop()
        for control_id in list(self.pending):
            self._flush_value(control_id)
        self.controls.close()
        super().done(result)
