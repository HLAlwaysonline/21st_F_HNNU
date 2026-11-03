"""Shows the 2K301's C++ scan result, not a Python reimplementation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PySide6.QtCore import QIODevice, QSaveFile, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QLineEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter,QComboBox,QDoubleSpinBox,
    QVBoxLayout, QWidget,
)

from mjpeg_stream import MjpegStream

MAIN_BYPASS_REASONS={
    'disabled':'开关关闭','waiting_cruise':'等待手动启动正常巡航','watching_target':'观察目标底座',
    'preparing_speed':'目标已稳定，提前准备绕行速度','following':'跟随四点路径',
    'recovering_reference':'沿终点切线纠偏，等待当前道路接管','recovering_lane':'按当前道路恢复循迹并加速','cooldown':'本次完成，等待目标离场',
    'entry_speed_too_high':'进入点前未降到绕行速度，请增加准备距离',
    'near_road_missing':'近端道路不完整','road_tangent_uncertain':'当前道路方向不可靠',
    'ground_calibration_missing':'逆透视标定不可用','template_invalid':'四点模板无效',
    'click_range':'模板超出当前逆透视范围','click_outside_camera':'模板端点超出当前可见范围',
    'endpoint_must_be_white':'起点或回归点未落在当前白路上','end_tangent_missing':'回归点道路方向不完整',
    'recovery_lane_missing':'回归搜索达到时间或距离上限，仍未找到有效道路','recovery_timeout':'道路或速度交接超时',
    'route_off_path':'偏离路径过大','route_turn_not_following':'转向未跟上路径',
    'route_ready':'左绕路径已核验，等待手动启动巡航','waiting_control':'等待新鲜控制和陀螺仪反馈',
    'approach_previous_path':'沿此前有效路线接近，尚未到触发行',
    'approach_road_missing':'接近阶段近端道路不完整','approach_target_lost':'接近时丢失目标，停车检查',
    'approach_timeout':'保持接近路线超时，停车检查','main_bypass_left_only':'主程序当前只接入左绕',
}

class BoardVisionDialog(QDialog):
    image_received = Signal()
    telemetry_received = Signal(dict)

    def __init__(self, canvas_class, parent=None,
                 debug_port: int = 8091, image_port: int = 8081,
                 embedded: bool = False, config_path: Path | None = None) -> None:
        super().__init__(parent)
        if embedded:
            self.setWindowFlags(Qt.Widget)
        self.setWindowTitle("板端扫线 · 环岛与十字调试")
        self.resize(1280, 820)
        self.socket = QTcpSocket(self)
        self.socket.connected.connect(self._connected)
        self.socket.disconnected.connect(self._disconnected)
        self.socket.readyRead.connect(self._read_lines)
        self.socket.errorOccurred.connect(self._socket_error)
        self._input = bytearray()
        self._get_pending = False
        self._request_sent_at = 0.0
        self._want_connection = False
        self.retry_timer = QTimer(self)
        self.retry_timer.setSingleShot(True)
        self.retry_timer.timeout.connect(self._retry_connection)
        self._last_state_at = 0.0
        self._last_frame = -1
        self._last_frame_at = 0.0
        self._connected_at = 0.0
        self._last_image_at = 0.0
        self._initial_state = True
        self.applied_config: tuple[int, ...] | None = None
        self._pending_apply: tuple[int, ...] | None = None
        self._pending_save: tuple[int, ...] | None = None
        self.config_path = config_path or Path("/home/hl/05_AI/01_codex/03_Data/vision-host/board_vision_params.json")
        self._error_text = ""
        self._camera_sequence = -1
        self._camera_pending = False
        self._camera_pending_sequence = 0
        self._camera_pending_at = 0.0
        self.motion_data = None
        self.main_bypass_data=None;self._main_bypass_at=0.;self._main_bypass_pending=None;self._main_bypass_synced=False;self._main_bypass_error=""
        self._control_path_valid=None;self._control_path_at=0.
        self._motion_at = 0.0
        self._motion_age = 0.0
        self._last_query_at = 0.0
        self.image_fps = 0.0
        self._image_count = 0
        self._image_fps_since = time.monotonic()
        self._stream_status = ""
        self._last_system_at = 0.0
        self._last_system_timestamp = -1
        self._image_enabled = True
        self.stream = MjpegStream()
        self.stream_sequence = 0
        self.debug_port = debug_port
        self.image_port = image_port

        layout = QVBoxLayout(self)
        self.source_controls = QWidget()
        source = QHBoxLayout(self.source_controls)
        source.setContentsMargins(0, 0, 0, 0)
        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("龙芯板 IP，例如 10.193.130.108")
        self.connect_button = QPushButton("连接板端诊断")
        self.connect_button.clicked.connect(self.connect_board)
        self.disconnect_button = QPushButton("断开")
        self.disconnect_button.clicked.connect(self.disconnect_board)
        source.addWidget(QLabel("板子地址"))
        source.addWidget(self.host_edit, 1)
        source.addWidget(QLabel("诊断 TCP 8091 · 板端叠加图 HTTP 8081"))
        source.addWidget(self.connect_button)
        source.addWidget(self.disconnect_button)
        layout.addWidget(self.source_controls)
        self.source_controls.setVisible(not embedded)

        self.content_splitter = QSplitter(Qt.Horizontal)
        self.content_splitter.setChildrenCollapsible(False)
        self.content_splitter.setHandleWidth(8)
        image_pane = QWidget()
        image_pane.setMinimumWidth(320)
        image_layout = QVBoxLayout(image_pane)
        image_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel("未连接；需将新编译的板端 main 更新到板子并启动。")
        image_layout.addWidget(self.status_label)
        self.canvas = canvas_class("等待板端叠加图（由 2K301 C++ 生成）")
        image_layout.addWidget(self.canvas, 1)
        self.result_label = QLabel("板端结果：—")
        self.result_label.setWordWrap(True)
        image_layout.addWidget(self.result_label)
        self.path_label = QLabel("板端前瞻偏差：—")
        self.path_label.setWordWrap(True)
        image_layout.addWidget(self.path_label)
        self.content_splitter.addWidget(image_pane)

        parameter_pane = QWidget()
        parameter_layout = QVBoxLayout(parameter_pane)
        self.parameter_layout = parameter_layout
        parameter_layout.setContentsMargins(6, 0, 6, 0)
        parameter_layout.setSpacing(10)
        parameter_scroll = QScrollArea()
        parameter_scroll.setMinimumWidth(280)
        parameter_scroll.setWidgetResizable(True)
        parameter_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        parameter_scroll.setWidget(parameter_pane)
        self.content_splitter.addWidget(parameter_scroll)
        self.content_splitter.setStretchFactor(0, 1)
        self.content_splitter.setStretchFactor(1, 0)
        self.content_splitter.setSizes([900, 360])
        layout.addWidget(self.content_splitter, 1)

        resources = QGroupBox("龙芯板资源占用（每秒采样）")
        resource_layout = QVBoxLayout(resources)
        self.cpu_bar = QProgressBar()
        self.memory_bar = QProgressBar()
        for bar in (self.cpu_bar, self.memory_bar):
            bar.setRange(0, 10000)
            resource_layout.addWidget(bar)
        self.cpu_bar.setToolTip("板子所有 CPU 核心的总体使用率，范围 0～100%")
        self.memory_bar.setToolTip("已占用内存 = MemTotal − MemAvailable，不把全部缓存视为不可用")
        self.system_status_label = QLabel()
        self.system_status_label.setWordWrap(True)
        resource_layout.addWidget(self.system_status_label)
        parameter_layout.addWidget(resources)
        self._clear_system_display("未连接板端")

        camera = QGroupBox("板端摄像头采集")
        camera_layout = QVBoxLayout(camera)
        camera_row = QHBoxLayout()
        self.camera_fps = self._spin(1, 180, 90)
        self.camera_apply = QPushButton("同步到板端")
        self.camera_apply.setEnabled(False)
        self.camera_apply.clicked.connect(self.apply_camera_fps)
        camera_row.addWidget(QLabel("采集帧率"))
        camera_row.addWidget(self.camera_fps)
        camera_row.addWidget(self.camera_apply)
        camera_row.addStretch(1)
        camera_layout.addLayout(camera_row)
        self.camera_status_label = QLabel("等待板端回读；需停车后调整，仅本次运行有效。")
        self.camera_status_label.setWordWrap(True)
        camera_layout.addWidget(self.camera_status_label)
        parameter_layout.addWidget(camera)
        self.motion_label = QLabel("板端速度 / PWM：等待回传")
        self.motion_label.setWordWrap(True)
        parameter_layout.addWidget(self.motion_label)

        bypass=QGroupBox("正常巡航左绕（停车设置）")
        bypass_layout=QVBoxLayout(bypass)
        self.main_bypass_enabled=QCheckBox("启用目标板绕行")
        self.main_bypass_direction=QComboBox();self.main_bypass_direction.addItem("左绕（当前只接入左绕）")
        self.main_bypass_speed=QDoubleSpinBox();self.main_bypass_speed.setRange(.05,7);self.main_bypass_speed.setDecimals(2)
        self.main_bypass_speed.setValue(1.0);self.main_bypass_speed.setSuffix(" 米/秒")
        self.main_bypass_apply=QPushButton("读取已保存四点并应用开关")
        self.main_bypass_apply.setEnabled(False);self.main_bypass_apply.clicked.connect(self.apply_main_bypass)
        self.main_bypass_status=QLabel("需新版板端；每次程序启动默认关闭，不自动启动巡航。")
        self.main_bypass_status.setWordWrap(True)
        for widget in (self.main_bypass_enabled,self.main_bypass_direction,QLabel("绕行速度上限（受当前巡航上限约束）"),
                       self.main_bypass_speed,self.main_bypass_apply,self.main_bypass_status):bypass_layout.addWidget(widget)
        parameter_layout.addWidget(bypass)

        basic = QGroupBox("基础扫线参数（修改后点击应用到板端）")
        basic_layout = QVBoxLayout(basic)
        basic_layout.setSpacing(8)
        self.threshold = self._spin(0, 255, 120)
        self.auto = QCheckBox("大津自动阈值")
        self.auto.setChecked(True)
        self.bottom = self._spin(0, 93, 27)
        self.width = self._spin(1, 160, 6)
        self.shift = self._spin(1, 160, 18)
        self.lookahead = self._spin(18, 36, 36)
        self.lookahead.setReadOnly(True)
        self.lookahead.setButtonSymbols(QSpinBox.NoButtons)
        self.threshold.setToolTip("固定二值化阈值；开启大津法时使用板端自动计算值")
        self.bottom.setToolTip("仍采集160×120；裁切后默认保留160×68。画面顶部为第0行，前瞻及结果行号按裁切后的画面显示。")
        self.width.setToolTip("允许跟踪的连续白色区域最小宽度，单位为原始图像像素")
        self.shift.setToolTip("相邻扫描行的白色区域中心最大位移，单位为像素")
        self.lookahead.setToolTip("板端自动前瞻：裁切后y=18～36，从顶部第0行开始，越大越近。急弯或远端不足时靠近36行，直线逐步恢复18行；这里只读显示实际选中行。完整中线不受前瞻行截断。")
        self.auto.toggled.connect(lambda checked: self.threshold.setEnabled(not checked))
        self.threshold.setEnabled(not self.auto.isChecked())
        basic_items = (("固定阈值", self.threshold), ("底部跳过行数", self.bottom),
                       ("最小白色宽度", self.width), ("每行最大位移", self.shift),
                       ("动态前瞻 y（裁切后18～36）", self.lookahead))
        for index, (title, widget) in enumerate(basic_items):
            pair = QHBoxLayout()
            pair.setSpacing(5)
            pair.addWidget(QLabel(title))
            pair.addWidget(widget)
            if index == 0:
                pair.addWidget(self.auto)
            pair.addStretch(1)
            basic_layout.addLayout(pair)
        parameter_layout.addWidget(basic)

        elements = QGroupBox("元素候选条件（向远处观察左右边界的外扩像素）")
        element_layout = QVBoxLayout(elements)
        element_layout.setSpacing(8)
        self.cross = self._spin(1, 160, 15)
        self.ring = self._spin(1, 160, 13)
        self.stable = self._spin(0, 160, 4)
        self.cross.setToolTip("左右边界都向外展开达到此值时，判为十字候选")
        self.ring.setToolTip("一侧向外展开达到此值时，检查环岛候选")
        self.stable.setToolTip("环岛候选的另一侧允许的最大外扩像素；不是帧数")
        element_items = (("十字双侧外扩 ≥", self.cross),
                         ("环岛单侧外扩 ≥", self.ring),
                         ("环岛另一侧外扩 ≤", self.stable))
        for title, widget in element_items:
            pair = QHBoxLayout()
            pair.setSpacing(5)
            pair.addWidget(QLabel(title))
            pair.addWidget(widget)
            pair.addStretch(1)
            element_layout.addLayout(pair)
        parameter_layout.addWidget(elements)
        self.apply_button = QPushButton("应用参数到板端（本次运行）")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply_config)
        parameter_layout.addWidget(self.apply_button)
        self.save_config_button = QPushButton("保存参数到电脑和板端")
        self.save_config_button.setEnabled(False)
        self.save_config_button.clicked.connect(self.save_config)
        self.load_config_button = QPushButton("读取板端参数文件")
        self.load_config_button.clicked.connect(self.load_config)
        parameter_layout.addWidget(self.save_config_button)
        self.save_status_label = QLabel("动态前瞻18～36；尚未保存本次参数")
        self.save_status_label.setWordWrap(True)
        parameter_layout.addWidget(self.save_status_label)
        parameter_layout.addWidget(self.load_config_button)
        note = QLabel("画面和结果来自板端 C++。应用只影响本次运行；保存同时写入电脑和板端，重启后恢复。\n"
                      "画面顶部为第0行；前瞻及结果中的行号均按裁切后的画面显示。\n"
                      "扫线为1像素细线，按本帧可靠范围显示；红横线为前瞻行，紫点为有效中线交点。\n"
                      "方向兜底时只提供转向参考，不显示紫色交点，仍保留原失效停车期限。\n"
                      "拐点：紫色 L 为左边，青色 R 为右边；D 下拐点、U 上拐点、? 分类未定。"
                      "需更新板端绘图程序后显示。")
        note.setWordWrap(True)
        parameter_layout.addWidget(note)
        parameter_layout.addStretch(1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(100)
        # Image refresh must not inherit the slower diagnostic polling cadence.
        self.image_timer = QTimer(self)
        self.image_timer.setTimerType(Qt.PreciseTimer)
        self.image_timer.timeout.connect(self._poll_image)
        self.image_timer.start(33)
        if self.config_path.exists():
            try:
                self._read_config(self.config_path)
                self.save_status_label.setText("已读取电脑保存记录；板端值以连接后的结果为准。")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self.status_label.setText("保存的参数文件无效；请核对板端参数后重新保存。")

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        box.setFixedWidth(70)
        return box

    def suggest_host(self, source: str) -> None:
        if self.host_edit.text().strip():
            return
        parsed = urlparse(source)
        if parsed.hostname:
            self.host_edit.setText(parsed.hostname)

    def connect_board(self) -> None:
        self.applied_config = None
        host = self.host_edit.text().strip()
        if not host or any(c in host for c in "/:@ "):
            self.status_label.setText("请只填写板子的 IP 或主机名。")
            return
        self.disconnect_board()
        self._initial_state = True
        self._error_text = ""
        self._last_frame = -1
        self._last_state_at = 0.0
        self._last_frame_at = 0.0
        self._last_image_at = 0.0
        self._want_connection = True
        self._request_sent_at = time.monotonic()
        self.socket.connectToHost(host, self.debug_port)
        self.status_label.setText("正在连接板端诊断服务…")

    def _clear_board_telemetry(self) -> None:
        self._camera_sequence = -1
        self._camera_pending = False
        self.camera_apply.setEnabled(False)
        self.camera_status_label.setText("等待板端回读；需停车后调整，仅本次运行有效。")
        self.motion_data = None
        self._motion_at = self._motion_age = self._last_query_at = 0.0
        self.motion_label.setText("板端速度 / PWM：等待回传")

    def apply_camera_fps(self) -> None:
        if self.socket.state() != QAbstractSocket.ConnectedState or not self.camera_apply.isEnabled():
            return
        self._camera_pending = True
        self._camera_pending_sequence = self._camera_sequence + 1
        self._camera_pending_at = time.monotonic()
        self.camera_apply.setEnabled(False)
        self.camera_status_label.setText("等待采集线程执行并回读；调整可能短暂停帧。")
        self.socket.write(f"CAMERA_FPS {self.camera_fps.value()}\n".encode("ascii"))

    def motion_lines(self) -> list[str]:
        fresh = (self.motion_data is not None and
                 time.monotonic() - self._motion_at + self._motion_age <= 0.5)
        if not fresh:
            reason = "数据过期" if self.motion_data is not None else "未收到板端数据"
            return [f"目标速度 m/s：左 — / 右 —（{reason}）",
                    "实际速度 m/s：左 — / 右 —", "板端PWM指令：左 — / 右 —"]
        powered, mode, lt, rt, lm, rm, left, right = self.motion_data
        lines=[f"目标速度 m/s：左 {lt / 1000:+.3f} / 右 {rt / 1000:+.3f}",
                f"实际速度 m/s：左 {lm / 1000:+.3f} / 右 {rm / 1000:+.3f}",
                f"板端PWM指令：左 {left:+d} / 右 {right:+d}" +
                ("（仅联调，无电机输出）" if not powered else "")]
        data=self.main_bypass_data
        if data and time.monotonic()-self._main_bypass_at<.5:
            lines.append(f"角速度 °/s：目标 {data['target_yaw_dps']:+.1f} / 实测 {data['measured_yaw_dps']:+.1f}"
                         if data['yaw_valid'] else "角速度：无有效反馈")
            lines.append(f"绕行：{self.main_bypass_status.text()}")
        return lines

    def apply_main_bypass(self):
        if not self.main_bypass_apply.isEnabled():return
        data=self.main_bypass_data
        try:
            from board_live_panel import read_template
            enabled=self.main_bypass_enabled.isChecked()
            template=read_template() if enabled else None
            points=template['offsets_mm'] if template else [[0,0]]*4
            sign=-1 if template and template['values']['right'] else 1
            values=template['values'] if template else {}
            command=[1,int(enabled),self.main_bypass_direction.currentIndex(),values.get('near_y',65),
                     self.main_bypass_speed.value(),values.get('route_accel_mmps2',400)/1000,
                     values.get('route_decel_mmps2',600)/1000]
            for x,y in points[1:]:command.extend((x*sign,y))
            self._main_bypass_pending=data['revision']+1
            self._main_bypass_error=""
            self.socket.write(("MAIN_BYPASS_SET "+" ".join(map(str,command))+"\n").encode('ascii'))
            self.main_bypass_apply.setEnabled(False)
            self.main_bypass_status.setText("等待板端确认；不会自动启动巡航。")
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.main_bypass_status.setText("模板读取失败："+str(exc))

    def cruise_start_block_reason(self):
        now=time.monotonic();data=self.main_bypass_data
        if data and now-self._main_bypass_at<.5:
            if data['control_age_ms']>20:return "板端控制采样尚未就绪或已过期"
            if not data['yaw_valid']:return "板端陀螺仪反馈无效"
            if data['enabled'] and data['stage']==4:return self.main_bypass_status.text()
        if self._control_path_valid is False and now-self._control_path_at<.5:
            return "当前路径无效；等待目标到触发行并显示左绕点位，或调整车位后检查画面"
        return ""

    def _connected(self) -> None:
        host = self.host_edit.text().strip()
        self._clear_board_telemetry()
        self.main_bypass_data=None;self._main_bypass_pending=None;self._main_bypass_synced=False;self.main_bypass_apply.setEnabled(False)
        self._control_path_valid=None;self._control_path_at=0.
        self._connected_at = time.monotonic()
        self._image_fps_since = self._connected_at
        self._image_count = 0
        self.image_fps = 0.0
        self._stream_status = ""
        self._last_system_at = 0.0
        self._last_system_timestamp = -1
        self._clear_system_display("等待板端资源监测数据…")
        self.apply_button.setEnabled(False)
        self.save_config_button.setEnabled(False)
        self.stream_sequence = 0
        if self._image_enabled:
            self.stream.start(f"http://{host}:{self.image_port}/stream")
        self._get_pending = True
        self._request_sent_at = time.monotonic()
        self._last_query_at = time.monotonic()
        self.socket.write(b"GET\n")
        self.status_label.setText("已连接板端，等待 C++ 扫线结果…")

    def _disconnected(self) -> None:
        self.main_bypass_data=None;self._main_bypass_pending=None;self.main_bypass_apply.setEnabled(False)
        self.main_bypass_status.setText("诊断已断开；普通巡航是否运行请查看遥控状态。")
        self._clear_board_telemetry()
        self._request_sent_at = 0.0
        self.image_fps = 0.0
        self._clear_system_display("板端连接已断开")
        self.apply_button.setEnabled(False)
        self.save_config_button.setEnabled(False)
        self.stream.stop()
        self.canvas.set_frame(None)
        self.result_label.setText("板端结果：—")
        self.path_label.setText("板端前瞻偏差：—")
        self.status_label.setText(self._error_text or "板端诊断连接已断开。")
        if self._want_connection and not self.retry_timer.isActive():
            self.retry_timer.start(1500)

    def _socket_error(self, _error) -> None:
        self._error_text = "板端诊断连接失败：" + self.socket.errorString()
        self.status_label.setText(self._error_text)
        self._recover_connection(self._error_text)

    def _recover_connection(self, message: str) -> None:
        if not self._want_connection:
            return
        self._clear_board_telemetry()
        self._error_text = message + "；正在重连，遥控需手动重新启用。"
        self._request_sent_at = 0.0
        self.socket.abort()
        self.stream.stop()
        self.apply_button.setEnabled(False)
        self.save_config_button.setEnabled(False)
        self.canvas.set_frame(None)
        self.status_label.setText(self._error_text)
        if not self.retry_timer.isActive():
            self.retry_timer.start(1500)

    def _retry_connection(self) -> None:
        if self._want_connection:
            self.connect_board()
            # Reconnect reads actual parameters but preserves unsent form edits.
            self._initial_state = False

    def disconnect_board(self) -> None:
        self._clear_board_telemetry()
        self._want_connection = False
        self.retry_timer.stop()
        self._request_sent_at = 0.0
        self._get_pending = False
        self.applied_config = None
        self.apply_button.setEnabled(False)
        self.save_config_button.setEnabled(False)
        self.stream.stop()
        self.socket.abort()
        self._input.clear()
        self._pending_save = self._pending_apply = None
        self.image_fps = 0.0
        self._last_system_at = 0.0
        self._last_system_timestamp = -1
        self._clear_system_display("未连接板端")
        self.canvas.set_frame(None)
        self.result_label.setText("板端结果：—")
        self.path_label.setText("板端前瞻偏差：—")
        self.status_label.setText("板端诊断连接已断开。")

    def _values(self) -> tuple[int, ...]:
        return (self.threshold.value(), int(self.auto.isChecked()),
                self.bottom.value(), self.width.value(), self.shift.value(),
                119 - self.bottom.value() - 61, self.cross.value(), self.ring.value(),
                self.stable.value())

    def _valid_values(self, values: tuple[int, ...]) -> bool:
        return 61 < 119 - self.bottom.value() and values[5] >= 1

    def save_config(self) -> None:
        values = self._values()
        if self.socket.state() != QAbstractSocket.ConnectedState:
            self.status_label.setText("请连接板端后保存，确保电脑与板端都写入成功。")
            return
        if not self._valid_values(values):
            self.status_label.setText("裁切后的起扫行必须大于36，底部跳过行数不能超过57。")
            return
        self._pending_save = self._pending_apply = values
        self.socket.write(("SAVE5 " + " ".join(map(str, values)) + "\n").encode("ascii"))
        self.status_label.setText("正在保存到板端，等待写盘确认…")
        self.save_status_label.setText("正在保存，等待板端写盘确认…")

    def _read_config(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("kind") != "board_vision" or payload.get("version") not in (3, 4, 5):
            raise ValueError("需要V3/V4/V5板端视觉参数文件")
        names = ("threshold", "auto_threshold", "bottom_skip", "min_width",
                 "max_shift", "lookahead_y", "cross_expand", "ring_expand", "stable_limit")
        values = list(payload["parameters"][name] for name in names)
        if type(values[5]) is not int or not (18 <= values[5] <= 36 if payload["version"] == 5 else 25 <= values[5] <= 118):
            raise ValueError("旧前瞻y参数无效")
        if payload["version"] == 4 and (payload.get("lookahead_mode") != "adaptive_y_45_55" or values[5] != 55):
            raise ValueError("动态前瞻策略不匹配")
        if payload["version"] == 5 and (payload.get("lookahead_mode") not in ("adaptive_y_43_61", "adaptive_y_45_61") or
                payload.get("lookahead_coordinates") != "cropped" or values[5] != 36):
            raise ValueError("自动前瞻策略或坐标不匹配")
        values[5] = 36  # 旧文件迁移为新自动范围；只读显示的实际行不作为固定设置。
        widgets = (self.threshold, self.auto, self.bottom, self.width,
                   self.shift, self.lookahead, self.cross, self.ring, self.stable)
        for value, widget in zip(values, widgets):
            low, high = (0, 1) if widget is self.auto else (widget.minimum(), widget.maximum())
            if type(value) is not int or not low <= value <= high:
                raise ValueError("参数类型或范围不正确")
        if not 61 < 119 - values[2]:
            raise ValueError("裁切后的起扫行必须大于36")
        for widget, value in zip(widgets, values):
            with QSignalBlocker(widget):
                widget.setChecked(bool(value)) if widget is self.auto else widget.setValue(value)
        self.threshold.setEnabled(not self.auto.isChecked())

    def load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "读取板端视觉参数", str(self.config_path.parent), "JSON 文件 (*.json)")
        if not path:
            return
        try:
            self._read_config(Path(path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            QMessageBox.warning(self, "板端视觉参数", f"读取失败：{exc}")
            return
        self.status_label.setText("参数已读入表单；点击保存可同时写入电脑和板端。")

    def apply_config(self) -> None:
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        values = self._values()
        if not self._valid_values(values):
            self.status_label.setText("裁切后的起扫行必须大于36，底部跳过行数不能超过57。")
            return
        self._pending_apply = values
        self.socket.write(("SET5 " + " ".join(map(str, values)) + "\n").encode("ascii"))
        self.status_label.setText("已发送参数，等待板端确认…")

    def _read_lines(self) -> None:
        self._input.extend(bytes(self.socket.readAll()))
        if len(self._input) > 4096:
            self.socket.abort()
            return
        while b"\n" in self._input:
            line, _, rest = self._input.partition(b"\n")
            self._input = bytearray(rest)
            self._handle_line(line.decode("ascii", errors="replace").strip())

    def _clear_system_display(self, message: str) -> None:
        self.cpu_bar.setValue(0)
        self.cpu_bar.setFormat("CPU：—")
        self.memory_bar.setValue(0)
        self.memory_bar.setFormat("内存：—")
        self.system_status_label.setText(message)

    def _handle_line(self, line: str) -> None:
        if line == "BOARDVISION 5":
            return
        if line.startswith("MAIN_BYPASS 1 "):
            try:
                data=json.loads(line[len("MAIN_BYPASS 1 "):])
                if (not isinstance(data,dict) or any(type(data[k]) is not bool for k in ('enabled','right','yaw_valid')) or
                    any(type(data[k]) is not int or data[k]<0 for k in ('revision','stage','mode','control_age_ms')) or
                    any(type(data[k]) not in (int,float) or not np.isfinite(data[k]) for k in
                        ('target_yaw_dps','measured_yaw_dps','left_mps','right_mps'))):return
                if data['stage']>5 or data['mode']>4 or not isinstance(data['reason'],str):return
            except (ValueError,KeyError,TypeError):return
            if self.main_bypass_data and data['revision']<self.main_bypass_data['revision']:return
            self.main_bypass_data=data;self._main_bypass_at=time.monotonic()
            acknowledged=self._main_bypass_pending==data['revision']
            if acknowledged:self._main_bypass_pending=None
            if not self._main_bypass_synced or acknowledged:
                self.main_bypass_enabled.setChecked(data['enabled']);self.main_bypass_direction.setCurrentIndex(0)
                if data['enabled'] and type(data.get('speed_mps')) in (int,float) and .05<=data['speed_mps']<=7:
                    self.main_bypass_speed.setValue(data['speed_mps'])
                self._main_bypass_synced=True
            self.main_bypass_apply.setEnabled(data['mode']==0 and data['control_age_ms']<=20 and self._main_bypass_pending is None)
            stages=("等待目标","四点跟随","恢复循迹","冷却","故障停车","左绕路径就绪")
            point=data.get('point',0)
            phase=("P0起点","P0→P1 左绕出","P1→P2 侧向通过","P2→P3 回到赛道")
            text=(stages[data['stage']] if data['enabled'] else "已关闭")+" · "+MAIN_BYPASS_REASONS.get(data['reason'],data['reason'])
            if data['enabled'] and data['stage']==1 and type(point) is int and 0<=point<=3:text=phase[point]+" · "+MAIN_BYPASS_REASONS.get(data['reason'],data['reason'])
            if data['stage']==4:text+="；停车后重新应用开关复位"
            self.main_bypass_status.setText(self._main_bypass_error or text)
            self.telemetry_received.emit(data)
            return
        if line.startswith("ERR main_bypass_"):
            self._main_bypass_pending=None
            self._main_bypass_error="板端拒绝："+line+"；请停车并关闭独立环岛/绕行调试后重试。"
            self.main_bypass_status.setText(self._main_bypass_error)
            return
        if line.startswith("ERR camera_"):
            self._camera_pending = False
            self.camera_apply.setEnabled(self._camera_sequence >= 0)
            self.camera_status_label.setText(
                "板端拒绝：请先停车并停用遥控/巡航，再调整帧率。"
                if line == "ERR camera_moving" else "板端拒绝帧率设置：" + line)
            return
        if line.startswith("ERR "):
            if self._pending_save is not None:
                self.save_status_label.setText("板端保存失败；未更新电脑保存记录：" + line)
            self._pending_save = self._pending_apply = None
            self.status_label.setText("板端拒绝参数：" + line)
            return
        if line.startswith("SAVED 5 "):
            try:
                saved = tuple(map(int, line.split()[2:]))
            except ValueError:
                return
            if saved != self._pending_save:
                return
            self._pending_save = None
            # Use the acknowledged values, even if the user edited the form in flight.
            names = ("threshold", "auto_threshold", "bottom_skip", "min_width", "max_shift",
                     "lookahead_y", "cross_expand", "ring_expand", "stable_limit")
            values = list(saved)
            values[5] = 94 - values[2] - values[5]
            payload = {"kind": "board_vision", "version": 5,
                       "lookahead_mode": "adaptive_y_43_61", "lookahead_coordinates": "cropped",
                       "parameters": dict(zip(names, values))}
            try:
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
                target = QSaveFile(str(self.config_path))
                data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                if not target.open(QIODevice.WriteOnly) or target.write(data) != len(data) or not target.commit():
                    raise OSError(target.errorString())
            except OSError as exc:
                self.save_status_label.setText(f"板端已保存，但电脑保存失败：{exc}")
                self.status_label.setText(self.save_status_label.text())
                return
            self.save_status_label.setText("最后一次两端保存：动态前瞻18～36；重启后继续自动选择。")
            self.status_label.setText("电脑和板端参数均已保存，重启后恢复保存值。")
            return
        parts = line.split()
        if len(parts) == 6 and parts[0] == "CAMERA":
            try:
                version, sequence, requested, actual, state = map(int, parts[1:])
            except ValueError:
                return
            if (version != 1 or sequence < self._camera_sequence or not 0 <= requested <= 180 or
                    not 0 <= actual <= 1000000 or state not in (0, 1, 2, 3)):
                return
            if self._camera_pending and sequence < self._camera_pending_sequence:
                return  # 不能用请求前已在途的旧状态冒充本次调帧确认。
            if self._camera_sequence < 0 and requested:
                self.camera_fps.setValue(requested)
            self._camera_sequence = sequence
            self.camera_apply.setEnabled(state != 1)
            if state != 1:
                self._camera_pending = False
            reported = f"{actual / 1000:.2f} FPS" if actual else "未知"
            status = ("就绪", "等待采集线程", "已完成", "失败，请检查板端摄像头日志")[state]
            self.camera_status_label.setText(
                f"请求 {requested} FPS · 驱动回读 {reported} · {status}\n"
                "采集帧率≠图传/显示帧率；请停车后调整。")
            return
        if len(parts) == 11 and parts[0] == "MOTION":
            try:
                version, age, powered, mode, lt, rt, lm, rm, left, right = map(int, parts[1:])
            except ValueError:
                return
            if (version != 1 or not 0 <= age <= 999999999 or powered not in (0, 1) or
                    mode not in (0, 1, 2, 3, 4) or max(abs(lt), abs(rt), abs(lm), abs(rm)) > 7000 or
                    max(abs(left), abs(right)) > 10000 or (not powered and (left or right))):
                return
            self.motion_data = powered, mode, lt, rt, lm, rm, left, right
            now = time.monotonic()
            self._motion_at = now
            self._motion_age = age / 1000 + (now - self._last_query_at if self._last_query_at else 0)
            self.motion_label.setText("\n".join(self.motion_lines()))
            return
        if len(parts) == 6 and parts[0] == "SYSTEM":
            try:
                version, timestamp, cpu, used, total = map(int, parts[1:])
            except ValueError:
                return
            if (version != 1 or timestamp < 0 or not -1 <= cpu <= 10000 or
                not ((used == total == -1) or (0 <= used <= total and total > 0))):
                return
            now = time.monotonic()
            if timestamp < self._last_system_timestamp:
                return
            if timestamp != self._last_system_timestamp:
                self._last_system_at = now
                self._last_system_timestamp = timestamp
            elif now - self._last_system_at > 3:
                return
            self.cpu_bar.setValue(max(0, cpu))
            self.cpu_bar.setFormat(f"CPU：{cpu / 100:.1f}%" if cpu >= 0 else "CPU：采样中 / 不可用")
            self.memory_bar.setValue(round(used / total * 10000) if total > 0 else 0)
            self.memory_bar.setFormat(f"内存：{used / total * 100:.1f}%" if total > 0 else "内存：不可用")
            self.system_status_label.setText(
                f"已用 {used / 1024:.0f} / 总计 {total / 1024:.0f} MiB"
                if total > 0 else "板端未能读取内存信息")
            return
        if len(parts) == 10 and parts[0] == "PATH":
            try:
                version, frame, timestamp, valid, target, center2, deviation2, width, rows = (
                    int(item) for item in parts[1:])
            except ValueError:
                return
            if version != 5:
                return
            if not 43 <= target <= 61:
                return
            self._control_path_valid=bool(valid);self._control_path_at=time.monotonic()
            self.lookahead.setValue(target - 25)
            if valid:
                width_text = f"赛道宽度 {width}px" if width > 0 else "赛道宽度未测（推断路径）"
                self.path_label.setText(
                    f"板端路径第 {frame} 帧 · 前瞻参考行 y={target - 25} · "
                    f"参考中线 x={center2 / 2:.1f} · 控制偏差 {deviation2 / 2:+.1f} px · "
                    f"{width_text} · 有效行 {rows} · 单调时间 {timestamp} ms")
            else:
                self.path_label.setText(
                    f"板端路径第 {frame} 帧无效：前瞻行 y={target - 25} 未找到完整赛道；"
                    "此帧偏差不能用于控制。")
            return
        if len(parts) != 23 or parts[0] != "STATE":
            return
        try:
            values = tuple(int(item) for item in parts[1:])
        except ValueError:
            return
        if values[0] != 5:
            self.apply_button.setEnabled(False)
            self.save_config_button.setEnabled(False)
            self.status_label.setText("板端诊断协议版本不匹配：请更新支持裁切后动态前瞻18～36的V5程序。")
            return
        (version, frame, used, sy, sl, sr, ty, tl, tr, rows,
         left, right, candidate, *config) = values
        if config[5] != 119 - config[2] - 61 or not 0 <= config[2] <= 57:
            return
        self._get_pending = False
        self._request_sent_at = 0.0
        self.applied_config = tuple(config)
        self._last_state_at = time.monotonic()
        self.apply_button.setEnabled(True)
        self.save_config_button.setEnabled(True)
        if frame != self._last_frame:
            self._last_frame = frame
            self._last_frame_at = self._last_state_at
        if self._initial_state or (frame > 0 and self._pending_apply is not None and
                                   tuple(config) == self._pending_apply):
            widgets = (self.threshold, self.auto, self.bottom, self.width,
                       self.shift, self.lookahead, self.cross, self.ring, self.stable)
            form_values = list(config)
            form_values[5] = self.lookahead.value()
            for widget, value in zip(widgets, form_values):
                with QSignalBlocker(widget):
                    if widget is self.auto:
                        widget.setChecked(bool(value))
                    else:
                        widget.setValue(value)
            self._initial_state = False
            self._pending_apply = None
            self.threshold.setEnabled(not self.auto.isChecked())
        names = ("普通/未命中", "十字候选", "左环岛候选", "右环岛候选", "远端参考行未找到")
        label = names[candidate] if 0 <= candidate < len(names) else "未知"
        self.result_label.setText(
            f"板端第 {frame} 帧 · 实际阈值 {used} · 有效行 {rows} · "
            f"起点 y={sy - 25 if sy >= 25 else -1} [{sl}, {sr}] · 远端参考行 y={ty - 25 if ty >= 25 else -1} [{tl}, {tr}] · "
            f"左外扩 {left:+d}px · 右外扩 {right:+d}px · {label}")
        if frame == 0:
            self.status_label.setText("诊断连接成功，等待板端摄像头有效帧。")
        elif self._pending_apply is None:
            if self._values() != tuple(config):
                self.status_label.setText("表单参数已修改，点击“应用参数到板端”后才生效。")
            else:
                self.status_label.setText("已接收板端 C++ 结果；保存按钮会同时持久保存到电脑和板端。")

    def set_image_enabled(self, enabled: bool) -> None:
        self._image_enabled = enabled
        self.stream.stop()
        self.canvas.set_frame(None)
        self.image_fps = 0.0
        self._last_image_at = 0.0
        self.stream_sequence = 0
        if enabled and self.socket.state() == QAbstractSocket.ConnectedState:
            self.stream.start(f"http://{self.host_edit.text().strip()}:{self.image_port}/stream")

    def _poll_image(self) -> None:
        if not self._image_enabled:
            return
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        sequence, data, status = self.stream.latest(self.stream_sequence)
        self._stream_status = status
        if data is not None:
            self.stream_sequence = sequence
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                self.canvas.set_frame(frame)
                self._last_image_at = time.monotonic()
                self._image_count += 1
                self.image_received.emit()
        now = time.monotonic()
        elapsed = now - self._image_fps_since
        if elapsed >= 1:
            self.image_fps = self._image_count / elapsed
            self._image_count = 0
            self._image_fps_since = now

    def _poll(self) -> None:
        now = time.monotonic()
        if not self.main_bypass_data or now-self._main_bypass_at>.5:self.main_bypass_apply.setEnabled(False)
        if self._want_connection and self._request_sent_at and now - self._request_sent_at > 3:
            self._recover_connection("板端诊断请求超过 3 秒无有效应答")
            return
        if self.socket.state() != QAbstractSocket.ConnectedState:
            return
        if not self._get_pending:
            self._get_pending = True
            self._request_sent_at = now
            self._last_query_at = now
            self.socket.write(b"GET\n")
        self.motion_label.setText("\n".join(self.motion_lines()))
        if self._camera_pending and now - self._camera_pending_at > 3:
            self.camera_status_label.setText("超过3秒未确认；结果未知，请等待回读或重连。")
        if self._last_system_at and now - self._last_system_at > 3:
            self._clear_system_display("资源数据超过 3 秒未更新")
        elif not self._last_system_at and self._connected_at and now - self._connected_at > 3:
            self._clear_system_display("板端未提供资源数据，需更新支持监测的 main")
        if (self._connected_at and now - self._connected_at > 2 and
            (not self._last_state_at or now - self._last_state_at > 2)):
            self.status_label.setText("板端诊断超过 2 秒无应答。")
        elif self._last_frame_at and now - self._last_frame_at > 2:
            self.status_label.setText("板端摄像头超过 2 秒没有新处理帧。")
        elif (self._image_enabled and self._connected_at and now - self._connected_at > 2 and
              (not self._last_image_at or now - self._last_image_at > 2)):
            self.status_label.setText("板端 8081 叠加图超过 2 秒没有新画面。")
        elif self._image_enabled and "正在重连" in self._stream_status:
            self.status_label.setText("板端叠加图中断，正在重连：" + self._stream_status)

    def closeEvent(self, event) -> None:
        self.disconnect_board()
        super().closeEvent(event)
