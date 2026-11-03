"""Linux desktop app for inspecting track-vision frames from many sources."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PySide6.QtCore import QSettings, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAbstractTextDocumentLayout, QIcon, QImage, QMouseEvent, QPalette,
    QPixmap, QPainter, QTextDocument,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from capture_stream import CaptureStream, parse_live_source
from camera_settings import CameraSettingsDialog
from mjpeg_stream import MjpegStream
from binary_stream import BinarySnapshotStream
from teleop_dock import TeleopDock
from board_vision_panel import BoardVisionDialog
from vision_core import VisionParams, analyze, warp_birdseye


APP_TITLE = "Linux 视觉调试上位机"
IMAGE_FILTER = "图片 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)"
VIDEO_FILTER = "视频 (*.mp4 *.avi *.mov *.mkv *.mjpeg *.mpg *.mpeg)"
MAX_PREVIEW_WIDTH = 1280
MAX_PREVIEW_HEIGHT = 720


def to_pixmap(frame: np.ndarray) -> QPixmap:
    if frame.ndim == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class FrameCanvas(QLabel):
    clicked = Signal(int, int)
    hovered = Signal(int, int)

    def __init__(self, empty_text: str = "等待图像") -> None:
        super().__init__(empty_text)
        self._empty_text = empty_text
        self._image: QPixmap | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(100, 75)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMouseTracking(True)
        self.setStyleSheet("background:#1b2230;color:#aab7c7;border-radius:6px;")
        self._coordinate_label = QLabel(self)
        self._coordinate_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._coordinate_label.setStyleSheet(
            "background:rgba(20,30,42,220);color:white;border:1px solid white;"
            "border-radius:4px;padding:3px 5px;"
        )
        self._coordinate_label.hide()

    def set_frame(self, frame: np.ndarray | None) -> None:
        old_size = self._image.size() if self._image is not None else None
        self._image = to_pixmap(frame) if frame is not None else None
        if self._image is None or self._image.size() != old_size:
            self._coordinate_label.hide()
        self._refresh()

    def _refresh(self) -> None:
        if self._image is None:
            self.clear()
            self.setText(self._empty_text)
            return
        self.setPixmap(
            self._image.scaled(self.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()
        self._coordinate_label.hide()

    def _image_position(self, event: QMouseEvent) -> tuple[int, int] | None:
        if self._image is None or self.pixmap() is None:
            return None
        shown = self.pixmap()
        left = (self.width() - shown.width()) / 2
        top = (self.height() - shown.height()) / 2
        px = event.position().x() - left
        py = event.position().y() - top
        if not (0 <= px < shown.width() and 0 <= py < shown.height()):
            return None
        x = min(self._image.width() - 1, int(px * self._image.width() / shown.width()))
        y = min(self._image.height() - 1, int(py * self._image.height() / shown.height()))
        return x, y

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        position = self._image_position(event)
        if position is not None:
            self._coordinate_label.setText(f"x={position[0]}  y={position[1]}")
            self._coordinate_label.adjustSize()
            x = round(event.position().x())
            y = round(event.position().y())
            label_x = x + 12
            label_y = y + 12
            if label_x + self._coordinate_label.width() > self.width():
                label_x = x - 12 - self._coordinate_label.width()
            if label_y + self._coordinate_label.height() > self.height():
                label_y = y - 12 - self._coordinate_label.height()
            self._coordinate_label.move(max(0, label_x), max(0, label_y))
            self._coordinate_label.show()
            self._coordinate_label.raise_()
            self.hovered.emit(*position)
        else:
            self._coordinate_label.hide()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._coordinate_label.hide()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._coordinate_label.hide()
        super().hideEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            position = self._image_position(event)
            if position is not None:
                self.clicked.emit(*position)
        super().mousePressEvent(event)


class VisionHost(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1440, 900)
        self.binary_stream = BinarySnapshotStream(self)
        self.stream: MjpegStream | CaptureStream | BinarySnapshotStream = MjpegStream()
        self.stream_sequence = 0
        self._board_raw_url: str | None = None
        self._pending_raw_action = None
        self.local_camera_path: str | None = None
        self.source_mode: str | None = None
        self.current_frame: np.ndarray | None = None
        self.current_result = None
        self.video: cv2.VideoCapture | None = None
        self.video_fps = 25.0
        self.video_count = 0
        self.video_index = 0
        self.recording: cv2.VideoWriter | None = None
        self.recording_log=None
        self.recorded_frames = 0
        self.recording_size: tuple[int, int] | None = None
        self.corners: list[tuple[int, int]] = []
        self.selecting_corners = False
        self.corner_frame_size: tuple[int, int] | None = None
        self.live_frame_count = 0
        self.live_fps_start = time.monotonic()
        self.last_frame_at = self.live_fps_start
        self.live_fps = 0.0
        self._build_ui()
        settings = QSettings("VisionHost", "LinuxVisionHost")
        saved_views = settings.value("visible_views")
        if isinstance(saved_views, str):
            selected = set(saved_views.split(",")) & set(self.view_order)
            if selected:
                for key, checkbox in self.view_checks.items():
                    with QSignalBlocker(checkbox):
                        checkbox.setChecked(key in selected)
                self._sync_view_preset()
                self._apply_view_layout()
        for key, splitter in (
            ("main_columns", self.main_splitter),
            ("preview_rows", self.preview_widget),
            ("preview_top", self.top_splitter),
            ("preview_bottom", self.bottom_splitter),
            ("board_columns", self.board_debug_dialog.content_splitter),
        ):
            saved = settings.value(key)
            if saved is not None:
                splitter.restoreState(saved)

        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self.next_video_frame)
        self.stream_timer = QTimer(self)
        self.stream_timer.timeout.connect(self.poll_stream)
        self.stream_timer.start(33)
        self._set_playback_enabled(False)
        self.statusBar().showMessage("填写板子 IP 或图像地址，连接后直接显示板端扫线和实际参数。")

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(9)

        source_row = QHBoxLayout()
        self.open_image_button = QPushButton("打开图片")
        self.open_image_button.clicked.connect(self.open_image)
        self.open_video_button = QPushButton("打开视频")
        self.open_video_button.clicked.connect(self.open_video)
        self.demo_button = QPushButton("示例画面")
        self.demo_button.clicked.connect(self.open_demo)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("MJPEG/RTSP 地址，或 /dev/video0、摄像头编号 0")
        self.url_edit.returnPressed.connect(self.connect_stream)
        self.connect_button = QPushButton("连接图像源")
        self.connect_button.clicked.connect(self.connect_stream)
        self.binary_button = QPushButton("板端原始二值图")
        self.binary_button.setToolTip("直接读取板端阈值后的纯二值像素，无扫线/文字，不在电脑重新二值化")
        self.binary_button.clicked.connect(self.connect_board_binary)
        self.disconnect_button = QPushButton("断开")
        self.disconnect_button.clicked.connect(self.disconnect_stream)
        self.camera_settings_button = QPushButton("摄像头设置")
        self.camera_settings_button.clicked.connect(self.show_camera_settings)
        self.record_button = QPushButton("录制实时画面")
        self.record_button.clicked.connect(self.toggle_recording)
        for widget in (
            self.open_image_button, self.open_video_button, self.demo_button,
            self.url_edit, self.connect_button, self.binary_button, self.disconnect_button,
            self.camera_settings_button, self.record_button,
        ):
            source_row.addWidget(widget)
        source_row.setStretch(3, 1)
        layout.addLayout(source_row)

        self.source_label = QLabel("来源：未打开")
        self.source_label.setObjectName("sourceLabel")
        layout.addWidget(self.source_label)

        self.hidden_views = QWidget(root)
        self.hidden_views.hide()

        self.view_toolbar = QWidget()
        view_row = QHBoxLayout(self.view_toolbar)
        view_row.setContentsMargins(0, 0, 0, 0)
        self.local_view_controls = QWidget()
        local_views = QHBoxLayout(self.local_view_controls)
        local_views.setContentsMargins(0, 0, 0, 0)
        local_views.addWidget(QLabel("画面显示"))
        self.view_preset = QComboBox()
        self.view_preset.addItems([
            "自选多图", "只看原图", "只看灰度图", "只看二值图",
            "只看边线图", "只看鸟瞰图", "显示全部五图",
        ])
        self.view_preset.currentIndexChanged.connect(self._on_view_preset)
        local_views.addWidget(self.view_preset)
        self.view_order = ("raw", "gray", "binary", "overlay", "bird")
        self.view_checks: dict[str, QCheckBox] = {}
        for index, (key, title) in enumerate((
            ("raw", "原图"), ("gray", "灰度"), ("binary", "二值"),
            ("overlay", "边线"), ("bird", "鸟瞰图"),
        )):
            checkbox = QCheckBox(title)
            checkbox.setChecked(index < 4)
            checkbox.toggled.connect(self._on_view_check)
            self.view_checks[key] = checkbox
            local_views.addWidget(checkbox)
        view_row.addWidget(self.local_view_controls)
        view_row.addStretch(1)
        self.teleop_button = QPushButton("遥控小车")
        self.teleop_button.clicked.connect(self.show_teleop)
        source_row.addWidget(self.teleop_button)
        layout.addWidget(self.view_toolbar)

        self.preview_widget = QSplitter(Qt.Vertical)
        self.top_splitter = QSplitter(Qt.Horizontal)
        self.bottom_splitter = QSplitter(Qt.Horizontal)
        for splitter in (self.preview_widget, self.top_splitter, self.bottom_splitter):
            splitter.setChildrenCollapsible(False)
            splitter.setHandleWidth(10)
            splitter.setOpaqueResize(True)
        self.raw_canvas = FrameCanvas()
        self.gray_canvas = FrameCanvas()
        self.binary_canvas = FrameCanvas()
        self.overlay_canvas = FrameCanvas()
        self.bird_canvas = FrameCanvas("请先标定鸟瞰图四角")
        self.raw_canvas.clicked.connect(self.on_raw_click)
        self.raw_canvas.hovered.connect(self.on_raw_hover)
        self.view_boxes: dict[str, QGroupBox] = {}
        for key, title, canvas in (
            ("raw", "原始画面", self.raw_canvas),
            ("gray", "灰度图", self.gray_canvas),
            ("binary", "二值图", self.binary_canvas),
            ("overlay", "边线 / 中线 / 偏差", self.overlay_canvas),
            ("bird", "鸟瞰图（逆透视）", self.bird_canvas),
        ):
            box = QGroupBox(title)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(7, 7, 7, 7)
            box_layout.addWidget(canvas)
            self.view_boxes[key] = box
        self.preview_widget.addWidget(self.top_splitter)
        self.preview_widget.addWidget(self.bottom_splitter)
        self.preview_widget.setMinimumWidth(380)
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(10)
        self.main_splitter.addWidget(self.preview_widget)
        side_panel = QWidget()
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(7, 3, 7, 3)
        side_layout.setSpacing(10)
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setMinimumWidth(300)
        side_scroll.setWidget(side_panel)
        self.main_splitter.addWidget(side_scroll)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.setSizes([1060, 350])
        self._apply_view_layout()

        controls = QGroupBox("离线视觉预览参数（不用于小车控制）")
        self.offline_controls = controls
        control_layout = QVBoxLayout(controls)
        control_layout.setSpacing(7)
        self.threshold_spin = self._spin(0, 255, 120)
        self.auto_checkbox = QCheckBox("大津自动阈值")
        self.bottom_spin = self._spin(0, 500, 4)
        self.width_spin = self._spin(1, 1000, 12)
        self.shift_spin = self._spin(1, 1000, 35)
        self.lookahead_spin = self._spin(0, 1000, 55)
        for title, widget in (
            ("固定阈值", self.threshold_spin),
            ("底部跳过行数", self.bottom_spin),
            ("最小白色宽度", self.width_spin),
            ("每行最大位移", self.shift_spin),
            ("前瞻距离（行）", self.lookahead_spin),
        ):
            pair = QHBoxLayout()
            pair.setSpacing(6)
            pair.addWidget(QLabel(title))
            pair.addWidget(widget)
            pair.addStretch(1)
            control_layout.addLayout(pair)
        control_layout.addWidget(self.auto_checkbox)
        self.left_checkbox = QCheckBox("左边线")
        self.right_checkbox = QCheckBox("右边线")
        self.center_checkbox = QCheckBox("中线")
        for box in (self.left_checkbox, self.right_checkbox, self.center_checkbox):
            box.setChecked(True)
            box.toggled.connect(self.refresh_analysis)
        line_checks = QHBoxLayout()
        for box in (self.left_checkbox, self.right_checkbox, self.center_checkbox):
            line_checks.addWidget(box)
        line_checks.addStretch(1)
        control_layout.addLayout(line_checks)
        for box in (self.threshold_spin, self.bottom_spin, self.width_spin,
                    self.shift_spin, self.lookahead_spin):
            box.valueChanged.connect(self.refresh_analysis)
        self.auto_checkbox.toggled.connect(self._auto_changed)
        side_layout.addWidget(controls)

        self.board_debug_dialog = BoardVisionDialog(FrameCanvas, self, embedded=True)
        self.board_debug_dialog.image_received.connect(self._write_recording_frame)
        self.board_debug_dialog.telemetry_received.connect(self._record_telemetry)
        self.teleop_dock = TeleopDock(root, self._teleop_video_ready)
        self.teleop_panel = self.teleop_dock.panel
        self.teleop_panel.cruise_start_check=self.board_debug_dialog.cruise_start_block_reason

        tools = QGroupBox("常用操作")
        tool_grid = QGridLayout(tools)
        self.perspective_button = QPushButton("标定鸟瞰图四角")
        self.perspective_button.clicked.connect(self.begin_perspective)
        self.clear_perspective_button = QPushButton("清除鸟瞰标定")
        self.clear_perspective_button.clicked.connect(self.clear_perspective)
        self.save_image_button = QPushButton("保存当前画面")
        self.save_image_button.clicked.connect(self.save_screenshot)
        self.save_raw_button = QPushButton("保存原始帧")
        self.save_raw_button.clicked.connect(self.save_raw_frame)
        self.save_config_button = QPushButton("保存参数")
        self.save_config_button.clicked.connect(self.save_config)
        self.load_config_button = QPushButton("读取参数")
        self.load_config_button.clicked.connect(self.load_config)
        self.manual_button = QPushButton("使用手册")
        self.manual_button.clicked.connect(self.show_manual)
        self.info_label = QLabel("阈值：—   有效行：—   前瞻偏差：—")
        for index, widget in enumerate((
            self.perspective_button, self.clear_perspective_button,
            self.save_image_button, self.save_raw_button,
            self.save_config_button, self.load_config_button,
            self.manual_button,
        )):
            tool_grid.addWidget(widget, index // 2, index % 2)
        side_layout.addWidget(tools)
        self.info_label.setWordWrap(True)
        side_layout.addWidget(self.info_label)
        side_layout.addStretch(1)
        self.workspace_tabs = QTabWidget()
        self.workspace_tabs.addTab(self.board_debug_dialog, "板端实时扫线")
        self.workspace_tabs.addTab(self.main_splitter, "电脑预览 / 图片 / 视频")
        layout.addWidget(self.workspace_tabs, 1)
        layout.addWidget(self.teleop_dock)
        board_tools = QGroupBox("常用操作")
        board_tool_layout = QGridLayout(board_tools)
        for index, (title, callback) in enumerate((
            ("保存板端画面", self.save_screenshot),
            ("保存原始帧", self.save_raw_frame),
            ("使用手册", self.show_manual),
            ("环岛分阶段调试", self.show_ring_debug),
            ("目标板绕障分阶段调试", self.show_board_debug),
        )):
            button = QPushButton(title)
            button.clicked.connect(callback)
            board_tool_layout.addWidget(button, index // 2, index % 2)
        parameters = self.board_debug_dialog.parameter_layout
        parameters.insertWidget(parameters.count() - 1, board_tools)

        self.playback_widget = QWidget()
        playback = QHBoxLayout(self.playback_widget)
        playback.setContentsMargins(0, 0, 0, 0)
        self.previous_button = QPushButton("上一帧")
        self.previous_button.clicked.connect(self.previous_video_frame)
        self.play_button = QPushButton("播放")
        self.play_button.clicked.connect(self.toggle_video)
        self.next_button = QPushButton("下一帧")
        self.next_button.clicked.connect(self.next_video_frame)
        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.sliderReleased.connect(self.seek_video)
        self.position_label = QLabel("0 / 0")
        self.speed_box = QComboBox()
        self.speed_box.addItems(["0.25×", "0.5×", "1×", "2×"])
        self.speed_box.setCurrentIndex(2)
        self.speed_box.currentIndexChanged.connect(self.update_video_speed)
        for widget in (
            self.previous_button, self.play_button, self.next_button,
            self.position_slider, self.position_label, QLabel("速度"), self.speed_box,
        ):
            playback.addWidget(widget)
        playback.setStretch(3, 1)
        layout.addWidget(self.playback_widget)
        self.workspace_tabs.currentChanged.connect(self._workspace_changed)
        self._workspace_changed(0)

        self.pixel_label = QLabel("原图像素：—")
        self.statusBar().addPermanentWidget(self.pixel_label)
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#f4f7fa; color:#182b3b; font-size:13px; }
            QGroupBox { border:1px solid #cbd6e1; border-radius:7px; margin-top:10px; font-weight:600; }
            QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; }
            QPushButton { background:#ffffff; border:1px solid #b9c9d6; border-radius:5px;
                          padding:5px 11px; min-height:24px; }
            QPushButton:hover { background:#e7f2ff; border-color:#5aa3e6; }
            QPushButton:disabled { color:#8999a8; background:#e9edf1; }
            QLineEdit, QSpinBox, QComboBox { background:white; border:1px solid #b9c9d6;
                                           border-radius:4px; padding:4px; min-height:24px; }
            QLabel#sourceLabel { color:#375e78; font-weight:600; }
            QSplitter::handle { background:#d3dee8; border-radius:3px; }
            QSplitter::handle:hover { background:#6ca8dc; }
        """)

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setFixedWidth(100)
        return spin

    def _on_view_preset(self, index: int) -> None:
        if index == 0:
            return
        keys = set(self.view_order) if index == 6 else {self.view_order[index - 1]}
        self._select_views(keys)

    def _on_view_check(self, checked: bool) -> None:
        if not any(box.isChecked() for box in self.view_checks.values()):
            sender = self.sender()
            if isinstance(sender, QCheckBox):
                with QSignalBlocker(sender):
                    sender.setChecked(True)
            self.statusBar().showMessage("至少保留一个画面。", 4000)
            return
        self._sync_view_preset()
        self._apply_view_layout()

    def _select_views(self, keys: set[str]) -> None:
        for key, checkbox in self.view_checks.items():
            with QSignalBlocker(checkbox):
                checkbox.setChecked(key in keys)
        self._sync_view_preset()
        self._apply_view_layout()

    def _sync_view_preset(self) -> None:
        selected = [key for key in self.view_order if self.view_checks[key].isChecked()]
        index = 6 if len(selected) == 5 else (
            self.view_order.index(selected[0]) + 1 if len(selected) == 1 else 0
        )
        with QSignalBlocker(self.view_preset):
            self.view_preset.setCurrentIndex(index)

    def _apply_view_layout(self) -> None:
        live = self.source_mode == "live"
        for key in ("binary", "overlay", "bird"):
            self.view_checks[key].setEnabled(not live)
        for index in range(3, 7):
            self.view_preset.model().item(index).setEnabled(not live)
        selected = [key for key in self.view_order if self.view_checks[key].isChecked()
                    and (not live or key in ("raw", "gray"))]
        if not selected:
            selected = ["gray"]
        top_count = len(selected) if len(selected) <= 2 else (len(selected) + 1) // 2
        for index, key in enumerate(selected):
            target = self.top_splitter if index < top_count else self.bottom_splitter
            target.addWidget(self.view_boxes[key])
            self.view_boxes[key].show()
        for key, box in self.view_boxes.items():
            if key not in selected:
                box.hide()
                box.setParent(self.hidden_views)
        self.bottom_splitter.setVisible(len(selected) > top_count)
        if self.current_frame is not None:
            self.refresh_analysis()

    def _auto_changed(self, checked: bool) -> None:
        self.threshold_spin.setEnabled(not checked)
        self.refresh_analysis()

    def _params(self) -> VisionParams:
        return VisionParams(
            threshold=self.threshold_spin.value(),
            auto_threshold=self.auto_checkbox.isChecked(),
            bottom_skip=self.bottom_spin.value(),
            min_width=self.width_spin.value(),
            max_shift=self.shift_spin.value(),
            lookahead=self.lookahead_spin.value(),
            show_left=self.left_checkbox.isChecked(),
            show_right=self.right_checkbox.isChecked(),
            show_center=self.center_checkbox.isChecked(),
        )

    def show_teleop(self) -> None:
        self.teleop_dock.show_controls(self.url_edit.text().strip())

    def _workspace_changed(self, index: int) -> None:
        if getattr(self,"_bypass_live_active",False):return
        if self.recording is not None:
            self._stop_recording()
        self.teleop_dock.hide_controls()
        if self.source_mode == "live" and self._board_raw_url:
            self._pending_raw_action = None
            self.stream.stop()
            if self.stream is self.binary_stream:
                self.stream = MjpegStream()
                self.view_boxes["raw"].setTitle("原始画面")
            self.board_debug_dialog.set_image_enabled(index == 0)
            if index == 0:
                if not self.board_debug_dialog._want_connection:
                    self.board_debug_dialog.connect_board()
            else:
                self._clear_display()
                self.stream_sequence = 0
                self.stream.start(self._board_raw_url)
        board_mode = index == 0
        self.view_toolbar.setVisible(not board_mode)
        self.local_view_controls.setVisible(not board_mode)
        self.playback_widget.setVisible(not board_mode)
        self.camera_settings_button.setVisible(not board_mode)
        self.connect_button.setText("连接板端" if board_mode else "连接图像源")
        self.url_edit.setPlaceholderText(
            "板子 IP（例如 10.193.130.108）或 http://板子IP:8080/stream"
            if board_mode else "MJPEG/RTSP 地址，或 /dev/video0、摄像头编号 0")
        self.refresh_analysis()

    def _teleop_video_ready(self) -> bool:
        if self.source_mode != "live":
            return False
        if self.workspace_tabs.currentIndex() == 0:
            # 以正在观看的扫线图判断；后台原图用于灰度录像、原始帧截图和电脑预览。
            panel = self.board_debug_dialog
            return (panel.canvas._image is not None
                    and time.monotonic() - panel._last_image_at <= 1.0)
        return (
            self.current_frame is not None
            and time.monotonic() - self.last_frame_at <= 1.0
        )

    def _release_video(self) -> None:
        self.video_timer.stop()
        self.play_button.setText("播放")
        if self.video is not None:
            self.video.release()
            self.video = None

    def _stop_previous_source(self) -> None:
        self._pending_raw_action = None
        self.teleop_panel.context_lost("切换图像源，遥控已停止")
        self.board_debug_dialog.disconnect_board()
        self._stop_recording()
        self._release_video()
        self.stream.stop()
        self.stream_sequence = 0
        self._board_raw_url = None
        self.camera_settings_button.setVisible(self.workspace_tabs.currentIndex() != 0)
        self.view_boxes["raw"].setTitle("原始画面")
        self.local_camera_path = None
        self.corners = []
        self.selecting_corners = False
        self.corner_frame_size = None
        self._set_playback_enabled(False)

    def _set_playback_enabled(self, enabled: bool) -> None:
        for widget in (
            self.previous_button, self.play_button, self.next_button,
            self.position_slider, self.speed_box,
        ):
            widget.setEnabled(enabled)

    def _clear_display(self) -> None:
        self.current_frame = None
        self.current_result = None
        for canvas in (
            self.raw_canvas, self.gray_canvas, self.binary_canvas,
            self.overlay_canvas, self.bird_canvas,
        ):
            canvas.set_frame(None)
        self.info_label.setText("阈值：—   有效行：—   前瞻偏差：—")
        self.pixel_label.setText("原图像素：—")

    def _load_frame(self, frame: np.ndarray) -> None:
        if frame is None or frame.size == 0:
            return
        height, width = frame.shape[:2]
        scale = min(1.0, MAX_PREVIEW_WIDTH / width, MAX_PREVIEW_HEIGHT / height)
        if scale < 1:
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        if self.corner_frame_size and self.corner_frame_size != (frame.shape[1], frame.shape[0]):
            self.corners = []
            self.corner_frame_size = None
            self.selecting_corners = False
            self.statusBar().showMessage("图像尺寸改变，已取消俯视图标定。", 5000)
        if self.current_frame is None:
            self._apply_view_layout()
        self.current_frame = frame.copy()
        self.refresh_analysis()
        if self.source_mode == "live" and self.workspace_tabs.currentIndex() != 0:
            self._write_recording_frame()

    def refresh_analysis(self) -> None:
        self.offline_controls.setEnabled(self.source_mode != "live")
        self.offline_controls.setVisible(self.stream is not self.binary_stream)
        self.local_view_controls.setVisible(self.workspace_tabs.currentIndex() != 0 and
                                           self.stream is not self.binary_stream)
        if self.current_frame is None or self.workspace_tabs.currentIndex() == 0:
            return
        if self.source_mode == "live":
            self.current_result = None
            gray = (self.current_frame if self.current_frame.ndim == 2 else
                    cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2GRAY))
            self.raw_canvas.set_frame(self.current_frame)
            self.gray_canvas.set_frame(gray)
            for canvas in (self.binary_canvas, self.overlay_canvas, self.bird_canvas):
                canvas.set_frame(None)
            self.info_label.setText(
                "板端原始二值输入：160×120，像素0/255，无扫线/文字。电脑只接收显示。"
                if self.stream is self.binary_stream else
                "实时图仅作预览；二值化、扫线、偏差及底盘闭环全部由板端执行。请在板端标签查看。")
            return
        try:
            result = analyze(self.current_frame, self._params())
        except (ValueError, cv2.error, MemoryError) as exc:
            self.statusBar().showMessage(str(exc), 5000)
            return
        self.current_result = result
        raw = self.current_frame.copy()
        for index, point in enumerate(self.corners):
            cv2.circle(raw, point, 5, (0, 0, 255), -1)
            cv2.putText(raw, str(index + 1), (point[0] + 5, point[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        for key, canvas, frame in (
            ("raw", self.raw_canvas, raw),
            ("gray", self.gray_canvas, result.gray),
            ("binary", self.binary_canvas, result.binary),
            ("overlay", self.overlay_canvas, result.overlay),
        ):
            if self.view_checks[key].isChecked():
                canvas.set_frame(frame)
        if self.view_checks["bird"].isChecked() and len(self.corners) == 4:
            try:
                bird = warp_birdseye(self.current_frame, self.corners)
            except ValueError as exc:
                self.bird_canvas.set_frame(None)
                self.statusBar().showMessage(f"鸟瞰图无法生成：{exc}", 5000)
            else:
                self.bird_canvas.set_frame(bird)
        elif self.view_checks["bird"].isChecked():
            self.bird_canvas.set_frame(None)
        deviation = "—（前瞻行未找到赛道）" if result.deviation_px is None else f"{result.deviation_px:+.1f} px"
        self.info_label.setText(
            f"阈值：{result.threshold}   有效行：{result.rows_found}   前瞻偏差：{deviation}"
        )

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择赛道图片", str(Path.home()), IMAGE_FILTER)
        if not path:
            return
        try:
            data = np.fromfile(path, dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("无法读取该图片")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        self._stop_previous_source()
        self.workspace_tabs.setCurrentIndex(1)
        self.source_mode = "image"
        self.source_label.setText(f"来源：图片  {path}")
        self._load_frame(frame)

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择赛道视频", str(Path.home()), VIDEO_FILTER)
        if not path:
            return
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            QMessageBox.warning(self, APP_TITLE, "无法打开视频。请检查格式或文件是否损坏。")
            return
        self._stop_previous_source()
        self.workspace_tabs.setCurrentIndex(1)
        self.video = capture
        self.source_mode = "video"
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.video_fps = fps if math.isfinite(fps) and 1 <= fps <= 240 else 25.0
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.video_count = int(count) if math.isfinite(count) and count > 0 else 0
        self.position_slider.setRange(0, max(0, self.video_count - 1))
        self._set_playback_enabled(True)
        self.source_label.setText(f"来源：视频  {path}")
        self._read_video_frame()

    def _read_video_frame(self) -> bool:
        if self.video is None:
            return False
        ok, frame = self.video.read()
        if not ok:
            self.video_timer.stop()
            self.play_button.setText("播放")
            self.statusBar().showMessage("视频播放结束。")
            return False
        self.video_index = max(0, int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        self.position_slider.setValue(self.video_index)
        self.position_label.setText(
            f"{self.video_index + 1} / {self.video_count or '?'}"
        )
        self._load_frame(frame)
        return True

    def next_video_frame(self) -> None:
        if self.source_mode == "video":
            self._read_video_frame()

    def previous_video_frame(self) -> None:
        if self.video is None:
            return
        self.video.set(cv2.CAP_PROP_POS_FRAMES, max(0, self.video_index - 1))
        self._read_video_frame()

    def seek_video(self) -> None:
        if self.video is None:
            return
        self.video.set(cv2.CAP_PROP_POS_FRAMES, self.position_slider.value())
        self._read_video_frame()

    def toggle_video(self) -> None:
        if self.video is None:
            return
        if self.video_timer.isActive():
            self.video_timer.stop()
            self.play_button.setText("播放")
        else:
            self.play_button.setText("暂停")
            self.update_video_speed()

    def update_video_speed(self) -> None:
        speed = (0.25, 0.5, 1.0, 2.0)[self.speed_box.currentIndex()]
        interval = max(5, round(1000 / (self.video_fps * speed)))
        if self.video_timer.isActive() or self.play_button.text() == "暂停":
            self.video_timer.start(interval)

    def open_demo(self) -> None:
        self._stop_previous_source()
        self.workspace_tabs.setCurrentIndex(1)
        height, width = 240, 320
        frame = np.full((height, width, 3), (45, 45, 50), dtype=np.uint8)
        road = np.asarray([(115, 0), (210, 0), (265, 239), (55, 239)], dtype=np.int32)
        cv2.fillPoly(frame, [road], (230, 230, 230))
        cv2.line(frame, (160, 0), (160, 239), (205, 205, 205), 1)
        self.source_mode = "image"
        self.source_label.setText("来源：内置示例赛道（用于检查界面）")
        self._load_frame(frame)

    def connect_board_binary(self) -> None:
        if getattr(self,"_bypass_live_active",False):return
        address = self.url_edit.text().strip()
        try:
            parsed = urlparse(address if "://" in address else "http://" + address)
            if (parsed.scheme != "http" or not parsed.hostname or ":" in parsed.hostname or
                    parsed.username or parsed.password or any(c.isspace() for c in address)):
                raise ValueError("请填写板子IP或HTTP图像地址")
            host, port = parsed.hostname, parsed.port or 8080
        except ValueError as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        self._stop_previous_source()
        self.workspace_tabs.setCurrentIndex(1)
        self._board_raw_url = f"http://{host}:{port}/stream"
        endpoint = f"http://{host}:{port}/binary.pgm"
        self.url_edit.setText(endpoint)
        self.source_mode = "live"
        self.stream = self.binary_stream
        self._clear_display()
        self._select_views({"raw"})
        self.view_boxes["raw"].setTitle("板端原始二值图（无扫线/文字）")
        self.stream_sequence = self.live_frame_count = 0
        self.live_fps = 0.0
        self.live_fps_start = self.last_frame_at = time.monotonic()
        self.teleop_panel.suggest_host(endpoint)
        self.board_debug_dialog.host_edit.setText(host)
        self.board_debug_dialog.set_image_enabled(False)
        self.board_debug_dialog.connect_board()
        self.stream.start(endpoint)
        self.source_label.setText(f"来源：板端原始二值图 · {endpoint} · 电脑只接收显示")
        self.camera_settings_button.hide()

    def connect_stream(self) -> None:
        if getattr(self,"_bypass_live_active",False):return
        address = self.url_edit.text().strip()
        if urlparse(address).path == "/binary.pgm" and self.workspace_tabs.currentIndex() != 0:
            self.connect_board_binary()
            return
        board_mode = self.workspace_tabs.currentIndex() == 0
        if board_mode:
            try:
                parsed = urlparse(address if "://" in address else "http://" + address)
                if (parsed.scheme != "http" or not parsed.hostname or
                        parsed.username or parsed.password or
                        any(char.isspace() for char in address)):
                    raise ValueError("请填写板子 IP 或不含空格的 HTTP 图像地址")
                host = parsed.hostname
                if ":" in host:
                    raise ValueError("当前板端连接请使用 IPv4 地址或主机名")
                address = f"http://{host}:{parsed.port or 8080}/stream"
            except ValueError as exc:
                QMessageBox.warning(self, APP_TITLE, str(exc))
                return
            self.url_edit.setText(address)
        try:
            kind, source = parse_live_source(address)
        except ValueError as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        self._stop_previous_source()
        self.teleop_panel.suggest_host(address)
        self.stream = MjpegStream() if kind == "mjpeg" else CaptureStream()
        self._board_raw_url = source if board_mode else None
        if not board_mode:
            self.stream.start(source)
        if kind == "capture" and (isinstance(source, int) or source.startswith("/dev/")):
            self.local_camera_path = f"/dev/video{source}" if isinstance(source, int) else source
        self.source_mode = "live"
        self._clear_display()
        self.live_frame_count = 0
        self.live_fps_start = time.monotonic()
        self.last_frame_at = self.live_fps_start
        self.live_fps = 0.0
        self.source_label.setText(f"来源：实时图像  {address}")
        if board_mode:
            self.board_debug_dialog.host_edit.setText(host)
            self.board_debug_dialog.set_image_enabled(True)
            self.board_debug_dialog.connect_board()
            self.source_label.setText(f"板端：{host} · 扫线画面 8081 · 诊断/调参 8091 · 原图 {parsed.port or 8080} 按需接收")
        self.statusBar().showMessage("正在连接图像源…")

    def disconnect_stream(self) -> None:
        self._pending_raw_action = None
        self.teleop_panel.context_lost("图像流已断开，遥控已停止")
        self.board_debug_dialog.disconnect_board()
        if self.source_mode == "live":
            self._stop_recording()
            self.stream.stop()
            self.source_mode = None
            self._board_raw_url = None
            self.local_camera_path = None
            self.source_label.setText("来源：已断开实时图像")
            self.statusBar().showMessage("图像流已断开。")

    def show_camera_settings(self) -> None:
        if self.local_camera_path is None:
            QMessageBox.information(self, APP_TITLE, "请先连接本机 USB 摄像头，例如 /dev/video2。网络图像源不能从这里调曝光。")
            return
        try:
            dialog = CameraSettingsDialog(self.local_camera_path, self)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, APP_TITLE, f"无法读取摄像头设置：{exc}")
            return
        dialog.exec()

    def poll_stream(self) -> None:
        if self.source_mode != "live":
            return
        if (self.workspace_tabs.currentIndex() == 0 and self._board_raw_url
                and self._pending_raw_action is None):
            recording_status = f" · 录制中：{self.recorded_frames} 帧" if self.recording is not None else ""
            self.statusBar().showMessage(
                f"板端扫线显示：{self.board_debug_dialog.image_fps:.1f} 帧/秒 · 原图按需接收{recording_status}")
            return
        sequence, data, status = self.stream.latest(self.stream_sequence)
        if data is not None:
            self.stream_sequence = sequence
            try:
                frame = (cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                         if isinstance(data, bytes) else data)
            except cv2.error:
                frame = None
            if frame is not None:
                self._load_frame(frame)
                self.live_frame_count += 1
                self.last_frame_at = time.monotonic()
                if self._pending_raw_action is not None:
                    action, self._pending_raw_action = self._pending_raw_action, None
                    action()
                    if self.workspace_tabs.currentIndex() == 0:
                        self.stream.stop()
        now = time.monotonic()
        if now - self.live_fps_start >= 1:
            self.live_fps = self.live_frame_count / (now - self.live_fps_start)
            self.live_fps_start = now
            self.live_frame_count = 0
        if ("正在重连" in status and self.recording is not None
                and self.workspace_tabs.currentIndex() != 0):
            self._stop_recording()
        stale = now - self.last_frame_at
        if stale >= 2:
            status += f"；{stale:.0f} 秒无新画面"
        recording_status = f"    录制中：{self.recorded_frames} 帧" if self.recording is not None else ""
        fps_status = (f"原图预览：{self.live_fps:.1f} · 板端扫线显示：{self.board_debug_dialog.image_fps:.1f} 帧/秒"
                      if self.workspace_tabs.currentIndex() == 0 else
                      f"预览：{self.live_fps:.1f} 帧/秒")
        self.statusBar().showMessage(
            f"{status}    {fps_status}{recording_status}"
        )

    def toggle_recording(self) -> None:
        if self.recording is not None:
            count = self.recorded_frames
            self._pending_raw_action = None
            self._stop_recording()
            self.statusBar().showMessage(f"录制结束，保存了 {count} 帧。", 6000)
            return
        if self._pending_raw_action is not None:
            self._pending_raw_action = None
            self._stop_recording()
            self.statusBar().showMessage("已取消等待原始画面。", 4000)
            return
        self._start_recording()

    def _with_raw_frame(self, action) -> None:
        # 板端页仅在保存原始帧时临时启动原图；录像直接使用扫线流。
        if (self.source_mode == "live" and self._board_raw_url
                and self.workspace_tabs.currentIndex() == 0):
            if self._pending_raw_action is None:
                self._pending_raw_action = action
                self.current_frame = None
                self.stream_sequence = 0
                self.live_fps = 0.0
                self.live_frame_count = 0
                self.live_fps_start = self.last_frame_at = time.monotonic()
                self.stream.start(self._board_raw_url)
                self.statusBar().showMessage("正在接收本次操作所需的原始画面…")
            return
        action()

    def _start_recording(self) -> None:
        board_mode = self.workspace_tabs.currentIndex() == 0
        if not self._teleop_video_ready():
            QMessageBox.information(self, APP_TITLE, "请先连接图像源并等待实时画面。")
            return
        default = str(Path("/home/hl/图片/智能车/视频录像")
                      / f"vision_{time.strftime('%Y%m%d_%H%M%S')}.avi")
        path, _ = QFileDialog.getSaveFileName(self, "录制实时画面", default, "AVI 视频 (*.avi)")
        if not path:
            return
        if not self._teleop_video_ready():
            self.statusBar().showMessage("实时画面已中断，请重新连接后录制。", 6000)
            return
        if not path.lower().endswith(".avi"):
            path += ".avi"
        frame = self._recording_frame()
        height, width = frame.shape[:2]
        fps = min(60.0, max(5.0, (self.board_debug_dialog.image_fps if board_mode
                                  else self.live_fps) or 15.0))
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps,
                                 (width, height), isColor=board_mode)
        if not writer.isOpened():
            QMessageBox.warning(self, APP_TITLE, "无法创建 AVI 文件，请检查保存路径。")
            return
        try:
            self.recording_log=Path(path).with_suffix('.jsonl').open('w',encoding='utf-8')
            self.recording_log.write(json.dumps({'schema':1,'kind':'recording','video':Path(path).name,
                'note':'Diagnostics arrival samples and video frame markers; not synchronized control-cycle samples.'})+'\n')
        except OSError as exc:
            writer.release();self._stop_recording()
            QMessageBox.warning(self,APP_TITLE,"无法创建遥测日志："+str(exc));return
        self.recording = writer
        self.recording_size = (width, height)
        self.recorded_frames = 0
        self.record_button.setText("停止录制")
        self._write_recording_frame(frame)
        content = "板端扫线画面" if board_mode else "摄像头灰度原图"
        self.statusBar().showMessage(f"正在录制{content}：{path}", 6000)

    def _recording_frame(self) -> np.ndarray:
        board_mode = self.workspace_tabs.currentIndex() == 0
        panel = self.board_debug_dialog
        if board_mode:
            snapshot = panel.canvas._image.scaledToWidth(MAX_PREVIEW_WIDTH, Qt.FastTransformation)
        else:
            raw = self.current_frame
            gray = raw if raw.ndim == 2 else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            snapshot = to_pixmap(gray)
        snapshot.setDevicePixelRatio(1.0)
        document = QTextDocument()
        document.setDefaultFont(panel.font())
        document.setPlainText("\n".join(panel.motion_lines()))
        document.setTextWidth(snapshot.width())
        text_height = math.ceil(document.size().height())
        # 独立黑底栏，不遮住摄像头画面和扫线；仅复制显示与板端快照。
        image = QImage(snapshot.width(), snapshot.height() + text_height, QImage.Format_RGB888)
        image.fill(Qt.black)
        painter = QPainter(image)
        painter.drawPixmap(0, 0, snapshot)
        painter.translate(0, snapshot.height())
        context = QAbstractTextDocumentLayout.PaintContext()
        context.palette.setColor(QPalette.Text, Qt.white)
        document.documentLayout().draw(painter, context)
        painter.end()
        pixels = np.ndarray((image.height(), image.width(), 3), np.uint8,
                            buffer=image.bits(), strides=(image.bytesPerLine(), 3, 1))
        frame = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR if board_mode else cv2.COLOR_RGB2GRAY)
        # MJPEG要求偶数尺寸；只复制最外侧一行/列，不改变原图构图。
        return cv2.copyMakeBorder(frame, 0, frame.shape[0] % 2,
                                 0, frame.shape[1] % 2, cv2.BORDER_REPLICATE)

    def _write_recording_frame(self, frame: np.ndarray | None = None) -> None:
        if self.recording is None:
            return
        try:
            if frame is None:
                frame = self._recording_frame()
            if (frame.shape[1], frame.shape[0]) != self.recording_size:
                width, height = self.recording_size
                scale = min(width / frame.shape[1], height / frame.shape[0])
                frame = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)),
                                          max(1, round(frame.shape[0] * scale))),
                                   interpolation=cv2.INTER_AREA)
                frame = cv2.copyMakeBorder(frame, 0, height - frame.shape[0],
                                          0, width - frame.shape[1], cv2.BORDER_CONSTANT,
                                          value=0)
            self.recording.write(frame)
            self.recorded_frames += 1
            if self.recording_log:self.recording_log.write(json.dumps({'kind':'frame','record_frame':self.recorded_frames,
                'host_monotonic':time.monotonic()})+'\n')
        except (cv2.error,OSError):
            self._stop_recording()
            self.statusBar().showMessage("录制失败，已停止。", 8000)

    def _record_telemetry(self,data):
        if self.recording_log is None:return
        try:
            self.recording_log.write(json.dumps({'kind':'telemetry','host_monotonic':time.monotonic(),
                'record_frame':self.recorded_frames,'telemetry':data},ensure_ascii=False,allow_nan=False)+'\n')
            self.recording_log.flush()
        except (OSError,ValueError):
            self._stop_recording();self.statusBar().showMessage("遥测日志写入失败，录像已停止。",8000)

    def _stop_recording(self) -> None:
        if self.recording_log is not None:
            try:self.recording_log.close()
            except OSError:pass
            self.recording_log=None
        if self.recording is not None:
            self.recording.release()
            self.recording = None
        self.recording_size = None
        self.record_button.setText("录制实时画面")
        if self._board_raw_url and self.workspace_tabs.currentIndex() == 0:
            self.stream.stop()

    def on_raw_hover(self, x: int, y: int) -> None:
        if self.current_frame is None:
            return
        if not (0 <= x < self.current_frame.shape[1] and 0 <= y < self.current_frame.shape[0]):
            return
        if self.current_frame.ndim == 2:
            self.pixel_label.setText(f"板端二值像素 ({x}, {y}) = {int(self.current_frame[y, x])}")
            return
        blue, green, red = (int(v) for v in self.current_frame[y, x])
        gray = round(0.114 * blue + 0.587 * green + 0.299 * red)
        self.pixel_label.setText(f"原图像素 ({x}, {y})  灰度 {gray}  BGR ({blue}, {green}, {red})")

    def on_raw_click(self, x: int, y: int) -> None:
        if not self.selecting_corners or self.current_frame is None:
            return
        self.corners.append((x, y))
        if len(self.corners) == 4:
            try:
                warp_birdseye(self.current_frame, self.corners)
            except ValueError as exc:
                self.corners = []
                self.selecting_corners = False
                QMessageBox.warning(self, APP_TITLE, str(exc))
                self.refresh_analysis()
                return
            self.corner_frame_size = (self.current_frame.shape[1], self.current_frame.shape[0])
            self.selecting_corners = False
            self.statusBar().showMessage("鸟瞰图已生成；原图、灰度、二值和边线图仍使用原始画面。", 6000)
        else:
            self.statusBar().showMessage(f"已选 {len(self.corners)} / 4 个角点。", 6000)
        self.refresh_analysis()

    def begin_perspective(self) -> None:
        if self.current_frame is None:
            QMessageBox.information(self, APP_TITLE, "请先打开图片、视频或实时图像。")
            return
        self.corners = []
        self.selecting_corners = True
        self.corner_frame_size = None
        self._select_views({"raw", "bird"})
        self.statusBar().showMessage("在左上原图依次点击：远处左、远处右、近处右、近处左。", 12000)
        self.refresh_analysis()

    def clear_perspective(self) -> None:
        self.corners = []
        self.selecting_corners = False
        self.corner_frame_size = None
        self.refresh_analysis()
        self.statusBar().showMessage("已清除鸟瞰图标定。", 4000)

    def save_screenshot(self) -> None:
        board_mode = self.workspace_tabs.currentIndex() == 0
        if (board_mode and self.board_debug_dialog.canvas._image is None) or (
            not board_mode and self.current_frame is None
        ):
            QMessageBox.information(self, APP_TITLE, "当前没有画面可保存。")
            return
        default = str(Path.home() / f"vision_{time.strftime('%Y%m%d_%H%M%S')}.png")
        path, _ = QFileDialog.getSaveFileName(self, "保存当前可见画面", default, "PNG 图片 (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        preview = self.board_debug_dialog.canvas if board_mode else self.preview_widget
        if not preview.grab().save(path, "PNG"):
            QMessageBox.warning(self, APP_TITLE, "截图保存失败。")
        else:
            self.statusBar().showMessage(f"截图已保存：{path}", 6000)

    def save_raw_frame(self) -> None:
        self._with_raw_frame(self._save_raw_frame)

    def _save_raw_frame(self) -> None:
        if self.current_frame is None:
            QMessageBox.information(self, APP_TITLE, "当前没有原始帧可保存。")
            return
        directory = (Path("/home/hl/05_AI/01_codex/03_Data")
                     if self.stream is self.binary_stream else Path.home())
        default = str(directory / f"vision_raw_{time.strftime('%Y%m%d_%H%M%S')}.png")
        path, _ = QFileDialog.getSaveFileName(self, "保存原始帧", default, "PNG 图片 (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            ok, encoded = cv2.imencode(".png", self.current_frame)
            if not ok:
                raise OSError("无法编码当前图像")
            encoded.tofile(path)
        except (OSError, cv2.error) as exc:
            QMessageBox.warning(self, APP_TITLE, f"原始帧保存失败：{exc}")
            return
        self.statusBar().showMessage(f"原始帧已保存：{path}", 6000)

    def save_config(self) -> None:
        default = str(Path.home() / "vision_host_params.json")
        path, _ = QFileDialog.getSaveFileName(self, "保存预览参数", default, "JSON 文件 (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        payload = {
            "version": 1,
            "parameters": asdict(self._params()),
            "perspective_corners": self.corners if len(self.corners) == 4 else [],
            "perspective_size": self.corner_frame_size,
        }
        try:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, APP_TITLE, f"参数保存失败：{exc}")
            return
        self.statusBar().showMessage(f"预览参数已保存：{path}", 6000)

    def load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "读取预览参数", str(Path.home()), "JSON 文件 (*.json)")
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if payload.get("version") != 1 or not isinstance(payload.get("parameters"), dict):
                raise ValueError("不是本程序的参数文件")
            params = payload["parameters"]
            number_widgets = (
                ("threshold", self.threshold_spin), ("bottom_skip", self.bottom_spin),
                ("min_width", self.width_spin), ("max_shift", self.shift_spin),
                ("lookahead", self.lookahead_spin),
            )
            check_widgets = (
                ("auto_threshold", self.auto_checkbox), ("show_left", self.left_checkbox),
                ("show_right", self.right_checkbox), ("show_center", self.center_checkbox),
            )
            for name, widget in number_widgets:
                if name in params:
                    value = params[name]
                    if not isinstance(value, int) or isinstance(value, bool) or not widget.minimum() <= value <= widget.maximum():
                        raise ValueError(f"参数 {name} 超出允许范围")
            for name, widget in check_widgets:
                if name in params:
                    if not isinstance(params[name], bool):
                        raise ValueError(f"参数 {name} 应为开关")
            corners = payload.get("perspective_corners", [])
            if corners:
                if len(corners) != 4 or any(
                    not isinstance(p, list) or len(p) != 2 or
                    any(not isinstance(v, int) or isinstance(v, bool) for v in p) for p in corners
                ):
                    raise ValueError("俯视图角点格式错误")
            saved_size = payload.get("perspective_size")
            if saved_size is not None and (
                not isinstance(saved_size, list) or len(saved_size) != 2 or
                any(not isinstance(v, int) or v <= 0 for v in saved_size)
            ):
                raise ValueError("俯视图尺寸格式错误")
            for name, widget in number_widgets:
                if name in params:
                    widget.setValue(params[name])
            for name, widget in check_widgets:
                if name in params:
                    widget.setChecked(params[name])
            current_size = None if self.current_frame is None else (
                self.current_frame.shape[1], self.current_frame.shape[0]
            )
            if corners and saved_size is not None and tuple(saved_size) == current_size:
                self.corners = [tuple(p) for p in corners]
                self.corner_frame_size = current_size
            else:
                self.corners = []
                self.corner_frame_size = None
            self.refresh_analysis()
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            QMessageBox.warning(self, APP_TITLE, f"参数读取失败：{exc}")
            return
        message = f"预览参数已读取：{path}"
        if corners and not self.corners:
            message += "；俯视图角点与当前图像尺寸不同，未应用。"
        self.statusBar().showMessage(message, 6000)

    def show_manual(self) -> None:
        path = Path(__file__).with_name("使用手册.md")
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, APP_TITLE, f"无法打开使用手册：{exc}")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("视觉调试上位机 · 使用手册")
        dialog.resize(850, 650)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setMarkdown(content)
        layout.addWidget(browser)
        close_button = QPushButton("关闭")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button, alignment=Qt.AlignRight)
        dialog.exec()

    def show_board_debug(self) -> None:
        from board_debug_dialog import BoardDebugDialog
        if not hasattr(self, "board_bypass_dialog"):
            self.board_bypass_dialog = BoardDebugDialog(FrameCanvas, self)
            self.board_bypass_dialog.live.connection_active.connect(self._bypass_connection_active)
        if not self.board_bypass_dialog.live._owns_connection:
            self.board_bypass_dialog.live.host_edit.setText(
                self.board_debug_dialog.host_edit.text() or self.url_edit.text())
        self.board_bypass_dialog.show()
        self.board_bypass_dialog.raise_()
        self.board_bypass_dialog.activateWindow()

    def _bypass_connection_active(self,active: bool) -> None:
        self._bypass_live_active=active
        if active:
            if hasattr(self,"ring_debug_dialog"):self.ring_debug_dialog.stop()
            self._stop_previous_source()
            self.binary_stream.stop()
            self.source_mode=None
            self.stream_timer.stop()
            self.teleop_dock.hide_controls()
            self._clear_display()
            self.board_debug_dialog.canvas.set_frame(None)
            self.source_label.setText("来源：绕障窗口独占实时画面；主窗口取流已停止")
            self.board_debug_dialog.status_label.setText("绕障调试中，普通扫线图像与诊断已断开")
        elif not getattr(self,"_closing",False):
            self.stream_timer.start(33)
            self.source_label.setText("来源：绕障调试已结束；需要时手动重新连接主画面")
        self.workspace_tabs.setEnabled(not active)
        for widget in (self.open_image_button,self.open_video_button,self.demo_button,self.url_edit,
            self.connect_button,self.binary_button,self.disconnect_button,self.camera_settings_button,
            self.record_button):
            widget.setEnabled(not active)

    def show_ring_debug(self) -> None:
        if hasattr(self,"board_bypass_dialog"):self.board_bypass_dialog.live.stop()
        from ring_debug_dialog import RingDebugDialog
        if not hasattr(self, "ring_debug_dialog"):
            self.ring_debug_dialog = RingDebugDialog(FrameCanvas, self)
            self.ring_debug_dialog.connection_active.connect(self._ring_connection_active)
        dialog = self.ring_debug_dialog
        if not dialog.isVisible():
            dialog.host_edit.setText(self.board_debug_dialog.host_edit.text() or self.url_edit.text())
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        if not dialog._owns_connection and dialog.host_edit.text().strip():
            dialog.connect_source()

    def _ring_connection_active(self, active: bool) -> None:
        # 8091为现有单客户端接口，窗口之间交接诊断连接，不操作遥控/动力连接。
        if active:
            if hasattr(self,"board_bypass_dialog"):self.board_bypass_dialog.live.stop()
            self._ring_restore_board = self.board_debug_dialog._want_connection
            self.board_debug_dialog.disconnect_board()
            self.board_debug_dialog.status_label.setText("普通扫线已让出连接，正在进行板端环岛调试。")
        elif getattr(self, "_ring_restore_board", False):
            self._ring_restore_board = False
            if not getattr(self, "_closing", False) and not getattr(self,"_bypass_live_active",False):
                self.board_debug_dialog.connect_board()
                self.board_debug_dialog._initial_state = False  # 保留普通参数区尚未应用的编辑。

    def closeEvent(self, event) -> None:
        if hasattr(self, "board_bypass_dialog") and self.board_bypass_dialog.is_building():
            QMessageBox.information(self, "正在构建", "请等待绕障引擎构建完成后关闭上位机。")
            event.ignore()
            return
        self._closing = True
        self._pending_raw_action = None
        if hasattr(self, "ring_debug_dialog"):
            self.ring_debug_dialog.close()
        if hasattr(self, "board_bypass_dialog"):
            self.board_bypass_dialog.close()
        self.stream_timer.stop()
        self.board_debug_dialog.close()
        self.teleop_dock.hide_controls()
        self.teleop_panel.shutdown()
        settings = QSettings("VisionHost", "LinuxVisionHost")
        settings.setValue(
            "visible_views",
            ",".join(key for key in self.view_order if self.view_checks[key].isChecked()),
        )
        for key, splitter in (
            ("main_columns", self.main_splitter),
            ("preview_rows", self.preview_widget),
            ("preview_top", self.top_splitter),
            ("preview_bottom", self.bottom_splitter),
            ("board_columns", self.board_debug_dialog.content_splitter),
        ):
            settings.setValue(key, splitter.saveState())
        self._stop_recording()
        self._release_video()
        self.stream.stop()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.svg"))))
    window = VisionHost()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
