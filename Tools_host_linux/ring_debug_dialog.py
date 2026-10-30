"""Board-computed ring debug; the PC only edits thresholds and displays telemetry/images."""
from __future__ import annotations

import json
import time
from urllib.parse import urlparse

import cv2
import numpy as np
from PySide6.QtCore import QIODevice, QSaveFile, Qt, QTimer, Signal
from PySide6.QtNetwork import QAbstractSocket, QTcpSocket
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from mjpeg_stream import MjpegStream
from ring_debug_core import PARAMETERS, STAGES, PARAMETER_FILE, MINIMUMS, LIMITS

RULES = {
    1: "由A点、封闭黑岛和对侧直边判别左右环；左环沿右边线、右环沿左边线直行接近，A到设定行后才确认P，确认前不锁P、不补AP。",
    2: "A/P补线期间选择直行路线，中线不穿向AP的环内一侧；本帧A消失且V出现，经确认后进入阶段3。",
    3: "左环沿当前左向中线、右环沿右向中线入环，直到V可靠离场；几何不足时从当前V重获同一环向外边界。",
    4: "V离场后恢复正常扫线及55行目标；检测到本帧内V后进入5。",
    5: "内V至画面环侧边缘补边：左环(0,58)、右环(159,58)，参与中线拟合；保留可信近端，直到内V可靠离场。",
    6: "左环先左转、右环先右转对准出口；本帧出环V出现后锁定直行，随后漏检也不回选环内支路；V可靠离场后回0。",
}


class RingDebugDialog(QDialog):
    connection_active = Signal(bool)

    def __init__(self, canvas_class, parent=None, debug_port=8091, image_port=8081):
        super().__init__(parent)
        self.setWindowTitle("环岛六阶段调试（左右环择线）")
        self.setWindowFlag(Qt.Window, True)
        self.resize(1200, 780)
        self.debug_port, self.image_port = debug_port, image_port
        self.defaults = {}
        self.applied = None
        self.applied_scan = None
        self.last_info = None
        self.last_overlay = None
        self.sequence = 0
        self.last_frame_at = self.last_image_at = 0.0
        self.last_frame = -1
        self._ready = self._pending = self._owns_connection = False
        self._apply_queued = False
        self._sent_at = self._connected_at = 0.0
        self._revision = 0
        self._drive = None
        self._drive_pending = None
        self._input = bytearray()
        self.stream = MjpegStream()
        self.socket = QTcpSocket(self)
        self.socket.connected.connect(self._connected)
        self.socket.disconnected.connect(self._disconnected)
        self.socket.readyRead.connect(self._read_lines)
        self.socket.errorOccurred.connect(self._error)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)

        layout = QVBoxLayout(self)
        note = QLabel("环岛扫线、状态、中线和偏差全部由板端计算，电脑只显示与调阈值。\n"
                      "普通道路使用55行中线，环内按六阶段选线；低速巡航由本窗口单独启停，关闭或断连即停。")
        note.setWordWrap(True)
        layout.addWidget(note)
        source = QHBoxLayout()
        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("板子IP或HTTP地址，例如 http://10.193.130.108:8080")
        self.connect_button = QPushButton("连接环岛调试画面")
        self.connect_button.clicked.connect(self.connect_source)
        self.stop_button = QPushButton("断开调试画面")
        self.stop_button.clicked.connect(self.stop)
        for widget in (self.host_edit, self.connect_button, self.stop_button):
            source.addWidget(widget)
        source.setStretch(0, 1)
        layout.addLayout(source)
        self.status_label = QLabel("未连接")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        drive_box = QGroupBox("环岛独立巡航 · 默认二档，与遥控已应用参数同步")
        drive_layout = QHBoxLayout(drive_box)
        self.cruise_start = QPushButton("启动环岛巡航")
        self.cruise_stop = QPushButton("停止环岛巡航（空格 / Esc）")
        self.cruise_status = QLabel("等待板端能力确认；连接不自动启动")
        self.cruise_status.setWordWrap(True)
        self.cruise_start.clicked.connect(self.start_cruise)
        self.cruise_stop.clicked.connect(self.stop_cruise)
        for widget in (self.cruise_start,self.cruise_stop,self.cruise_status):drive_layout.addWidget(widget)
        layout.addWidget(drive_box)
        for key in ("Space", "Escape"):
            shortcut = QShortcut(QKeySequence(key),self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.stop_cruise)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        image = QWidget()
        image_layout = QVBoxLayout(image)
        self.stage_label = QLabel("当前识别阶段：—")
        self.stage_label.setStyleSheet("font-size:18px;font-weight:bold")
        image_layout.addWidget(self.stage_label)
        self.canvas = canvas_class("等待板端环岛扫线图")
        image_layout.addWidget(self.canvas, 1)
        self.result_label = QLabel("中线 / 目标点：—")
        self.result_label.setWordWrap(True)
        image_layout.addWidget(self.result_label)
        self.feature_label = QLabel("特征点：—")
        self.feature_label.setWordWrap(True)
        image_layout.addWidget(self.feature_label)
        legend = QLabel("紫：左实测边界　青：右实测边界　绿：补线　红：中线　蓝：有效目标\n"
                        "黄点 A/P/V/IV/OV：入口/黑岛/入环V/内V/出环V。A*为沿用坐标；第六阶段不使用P。")
        legend.setWordWrap(True)
        image_layout.addWidget(legend)
        splitter.addWidget(image)

        side = QWidget()
        side.setMinimumWidth(380)
        controls = QVBoxLayout(side)
        base = QGroupBox("环岛基础扫线（应用到板端调试支路）")
        form = QGridLayout(base)
        self.scan_spins = []
        for index, (title, low, high, value) in enumerate((("底部跳过行数", 0, 64, 27),
                ("最小白色宽度", 1, 160, 6), ("每行最大位移", 1, 160, 18))):
            spin = QSpinBox(); spin.setRange(low, high); spin.setValue(value)
            form.addWidget(QLabel(title), 0, index)
            form.addWidget(spin, 1, index)
            self.scan_spins.append(spin)
        controls.addWidget(base)
        self.tabs = QTabWidget()
        self.spins = {}
        for stage, parameters in PARAMETERS.items():
            page = QWidget()
            rows = QVBoxLayout(page)
            title = QLabel(f"阶段{stage}：{STAGES[stage]}\n{RULES[stage]}")
            title.setWordWrap(True)
            rows.addWidget(title)
            form = QFormLayout()
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            for key, caption, maximum in parameters:
                spin = QSpinBox(page); spin.setRange(MINIMUMS.get(key,1), maximum)
                spin.valueChanged.connect(self._dirty)
                if key in ("exit_p_track_step", "p_exit_margin"):
                    spin.hide()  # 保持v2参数顺序/旧文件兼容；不再提供无效的P调节项。
                else:
                    form.addRow(caption, spin)
                self.spins[key] = spin
            rows.addLayout(form)
            rows.addStretch(1)
            scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(page)
            self.tabs.addTab(scroll, str(stage))
            self.tabs.setTabToolTip(stage - 1, f"阶段{stage}：{STAGES[stage]}")
        controls.addWidget(self.tabs, 1)
        hint = QLabel("参数页仅编辑；应用后从0重新识别。\n"
                      "像素按160×120原图，有效区25～92行；普通/发现/环内前瞻55行，环岛择线优先55行，不足时在55～80行取当前中线目标。")
        hint.setWordWrap(True)
        controls.addWidget(hint)
        self.apply_button = QPushButton("应用到板端并从0重新识别")
        self.apply_button.clicked.connect(self.apply)
        self.reset_button = QPushButton("恢复默认")
        self.reset_button.clicked.connect(self.restore_defaults)
        self.save_button = QPushButton("保存参数")
        self.save_button.clicked.connect(self.save)
        self.load_button = QPushButton("读取参数")
        self.load_button.clicked.connect(self.load)
        controls.addWidget(self.apply_button)
        commands = QHBoxLayout()
        for widget in (self.reset_button, self.save_button, self.load_button):
            commands.addWidget(widget)
        controls.addLayout(commands)
        for spin in self.scan_spins:
            spin.valueChanged.connect(self._dirty)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([760, 420])
        layout.addWidget(splitter, 1)
        self._set_ready(False)

    def _set_ready(self, ready):
        self._ready = ready
        for widget in (self.apply_button, self.reset_button, self.save_button, self.load_button, self.tabs, *self.scan_spins):
            widget.setEnabled(ready)
        self._drive_controls()

    def _drive_controls(self):
        drive = self._drive or {}
        running = drive.get("running",False)
        self.cruise_start.setEnabled(bool(self._ready and drive.get("supported") and drive.get("powered")
            and not running and not self._drive_pending and self.last_info
            and self.last_info["valid"] and time.monotonic()-self.last_frame_at<1.5
            and not self.apply_button.text().startswith("有修改")))
        self.cruise_stop.setEnabled(self._ready)
        self.apply_button.setEnabled(self._ready and not running and not self._drive_pending)
        self.reset_button.setEnabled(self._ready and not running and not self._drive_pending)

    def _drive_state(self, drive):
        if drive is None:
            self._drive = None
            self.cruise_start.setText("启动环岛巡航")
            self.cruise_status.setText("当前main无环岛巡航接口，请更新板端main")
        else:
            if not isinstance(drive,dict) or any(type(drive[k]) is not bool for k in ("supported","running","powered")):
                raise ValueError("巡航状态无效")
            speed = drive["speed_mps"]
            if (type(speed) not in (int,float) or not 0 <= speed <= 7 or
                    drive["supported"] and speed == 0 or not isinstance(drive["reason"],str)):
                raise ValueError("环岛巡航速度或原因无效")
            if any(type(drive[k]) is not int for k in ("left_pwm","right_pwm")):
                raise ValueError("环岛PWM状态无效")
            self._drive = drive
            self.cruise_start.setText(f"启动环岛巡航（{speed:.3f}米/秒）" if drive["supported"] else "启动环岛巡航")
            reason={"vision":"中线无效，已停车", "vision_source":"等待新环岛视觉帧", "disarmed":"已停车",
                    "busy":"请先停止手动/普通巡航", "drive_disabled":"当前main为只联调模式",
                    "control_not_ready":"等待控制采样", "running":"运行中", "stopped":"已停车",
                    "unsupported":"main未启用环岛巡航"}.get(drive["reason"],drive["reason"])
            mode="运行中" if drive["running"] else reason
            if not drive["supported"]:mode="当前main未启用环岛巡航"
            elif not drive["powered"]:mode="当前main无动力，使用 --cruise -1 启动板端"
            self.cruise_status.setText(f"板端：{mode} · 目标 {speed:.3f}米/秒 · PWM {drive['left_pwm']}/{drive['right_pwm']}")
        self._drive_controls()

    def start_cruise(self):
        self._drive_controls()
        if not self.cruise_start.isEnabled():return
        self._drive_pending="start"
        if self._pending:
            self.cruise_status.setText("已记录启动，等待当前回读完成后核对并发送")
        else:
            self._send("RING_CRUISE 1")
            self.cruise_status.setText("启动请求已发出，等待板端确认")
        self._drive_controls()

    def stop_cruise(self):
        if self.socket.state()!=QAbstractSocket.ConnectedState:return
        self._apply_queued=False;self._drive_pending="stop"
        self._send("RING_CRUISE 0")  # 停车不等待正在回读的图像/参数。
        self.socket.flush();self.cruise_status.setText("停车请求已发送，等待板端确认")
        self._drive_controls()

    def _set_values(self, values):
        for key, spin in self.spins.items():
            spin.setValue(values[key])

    def _dirty(self, *_):
        if hasattr(self, "apply_button"):
            self.apply_button.setText("有修改：应用到板端并从0重新识别")
            self._drive_controls()

    def _send(self, line):
        self.socket.write((line + "\n").encode("ascii"))
        self._pending = True
        self._sent_at = time.monotonic()

    def apply(self):
        if not self._ready or self._drive_pending or self._drive and self._drive["running"]:
            return False
        if self._pending:
            self._apply_queued = True
            self.status_label.setText("等待当前板端回读后应用阈值…")
            return True
        self._apply_queued = False
        values = [self.spins[k].value() for k in LIMITS]
        scan = [s.value() for s in self.scan_spins]
        self._send("RING_SET 2 " + " ".join(map(str, scan + values)))
        self._clear_result("等待板端应用并返回新帧")
        self.status_label.setText("阈值请求已发送，等待板端确认；未写入普通视觉参数或动力配置。")
        return True

    def restore_defaults(self):
        if self.defaults:
            self._set_values(self.defaults)
            self.apply()

    def connect_source(self):
        address = self.host_edit.text().strip()
        try:
            url = urlparse(address if "://" in address else "http://" + address)
            if url.scheme != "http" or not url.hostname or ":" in url.hostname or url.username or url.password or any(c.isspace() for c in address):
                raise ValueError("请填写板子IP或HTTP地址")
            host = url.hostname
        except ValueError as exc:
            self.status_label.setText(str(exc)); return
        self.stop()
        self._owns_connection = True
        self.connection_active.emit(True)
        self._connected_at = time.monotonic()
        self._host = host
        self.socket.connectToHost(host, self.debug_port)
        self.timer.start()
        self.status_label.setText("正在连接板端环岛调试，需更新后的main…")

    def _connected(self):
        self._input.clear()
        self._send("RING_OPEN")

    def _clear_result(self, reason):
        self.last_info = self.last_overlay = None
        self.canvas.set_frame(None)
        self.stage_label.setText("当前板端阶段：—")
        self.result_label.setText("板端中线 / 目标点：不可用，" + reason)
        self.feature_label.setText("板端特征点：—")

    def stop(self):
        self.timer.stop()
        if self.socket.state() == QAbstractSocket.ConnectedState:
            self.socket.write(b"RING_CLOSE\n")
            self.socket.flush()
        self.socket.abort()  # 服务端断连也释放调试模式，无需等待UI关闭。
        self.stream.stop()
        self._input.clear()
        self._pending = False
        self._apply_queued = False
        self._drive = None;self._drive_pending=None
        self.cruise_status.setText("已断开，环岛巡航停止；重新连接不自动启动")
        self._set_ready(False)
        self.applied = None
        self.last_frame = -1
        self.last_frame_at = self.last_image_at = 0.0
        self.sequence = 0
        self._clear_result("调试已断开")
        if self._owns_connection:
            self._owns_connection = False
            self.connection_active.emit(False)

    def _disconnected(self):
        self.stop()
        self.status_label.setText("环岛调试连接已断开；板端恢复普通视觉。")

    def _error(self, _):
        message = self.socket.errorString()
        self.stop()
        self.status_label.setText("板端环岛连接失败：" + message + "；需要更新板端main。")

    @staticmethod
    def _check_values(values):
        if not isinstance(values, dict) or set(values) != set(LIMITS) or any(
                type(v) is not int or not MINIMUMS.get(k,1) <= v <= LIMITS[k] for k,v in values.items()):
            raise ValueError("板端阈值字段或范围不正确；请同步更新板端main和上位机")

    def _read_lines(self):
        self._input.extend(bytes(self.socket.readAll()))
        if len(self._input) > 65536:
            self.stop();self.status_label.setText("板端数据过长，已断开");return
        while b"\n" in self._input:
            line, _, rest = self._input.partition(b"\n");self._input = bytearray(rest)
            try:
                self._line(line.decode("ascii").strip())
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self.stop();self.status_label.setText("板端环岛数据无效：" + str(exc));return

    def _line(self, line):
        if line == "BOARDVISION 5":
            return
        self._pending = False
        if line.startswith("ERR "):
            errors = {"ERR ring_autonomous":"当前为自动巡航/闭环测试，请先停止，再进入环岛调试。",
                      "ERR gear_uncalibrated":"请先在小车遥控中标定并保存二档，再进入环岛调试。",
                      "ERR busy":"请先停车并关闭电调输出，再进入环岛调试以加载二档。",
                      "ERR persist":"二档参数写入板端失败，请检查板端存储后重新连接。",
                      "ERR syntax":"当前板端不支持环岛调试，需要更新main后重启。",
                      "ERR ring_version":"板端与上位机环岛版本不一致，需要更新main和上位机。",
                      "ERR ring_inactive":"板端已退出环岛调试，请重新连接。"}
            self.stop();self.status_label.setText(errors.get(line, "板端拒绝环岛请求："+line));return
        if line.startswith(("RING_CONFIG 1 ", "RING 1 ", "RING_WAIT 1", "RING_CLOSED 1")):
            raise ValueError("旧七阶段板端不兼容六阶段调试，需要更新main后重启")
        if line.startswith("RING_CONFIG 2 "):
            data = json.loads(line[14:])
            self._check_values(data["values"]);self._check_values(data["defaults"])
            scan = data["scan"]
            if len(scan)!=3 or any(type(v) is not int for v in scan) or not (0<=scan[0]<=64 and 1<=scan[1]<=160 and 1<=scan[2]<=160):
                raise ValueError("板端扫线参数不正确")
            self.defaults = data["defaults"]
            self.applied = None
            self._revision = data["revision"]
            self._set_values(data["values"])
            for spin,value in zip(self.scan_spins, scan):spin.setValue(value)
            self._drive_state(data.get("drive"))
            self._set_ready(True)
            self.apply_button.setText("应用到板端并从0重新识别")
            self.stream.start(f"http://{self._host}:{self.image_port}/stream")
            self.status_label.setText("板端已接收环岛模式/阈值，等待实际计算新帧。")
        elif line == "RING_WAIT 2":
            self.status_label.setText("板端环岛模式已开启，等待采集线程计算。")
        elif line.startswith("RING_DRIVE 1 "):
            self._drive_pending=None
            self._drive_state(json.loads(line[13:]))
        elif line.startswith("RING 2 "):
            info = json.loads(line[7:])
            if info["source"] != "board" or type(info["stage"]) is not int or not 0<=info["stage"]<=6:
                raise ValueError("结果来源或阶段无效")
            if info["side"] not in ("left", "right", "none") or type(info["p_held"]) is not bool:
                raise ValueError("环岛种类或P沿用标志无效")
            if info["p_held"] and info["stage"]!=6:
                raise ValueError("环岛种类或P沿用阶段无效")
            if type(info["outer_points"]) is not int or info["outer_points"]<0:
                raise ValueError("外环扫线点数无效")
            if not isinstance(info["features"],dict) or set(info["features"])!={"A","P","V","IV","OV"}:
                raise ValueError("六阶段特征点字段不正确")
            if any(not isinstance(p,list) or len(p)!=2 or any(type(v) is not int for v in p)
                   for p in info["features"].values()):
                raise ValueError("特征点坐标无效")
            self._check_values(info["values"])
            if info["revision"] != self._revision:
                raise ValueError("结果阈值版本与板端确认不一致")
            if info["frame"] != self.last_frame:
                self.last_frame = info["frame"];self.last_frame_at = time.monotonic()
            self.last_info = info
            self._drive_state(info.get("drive"))
            self.applied = info["values"]
            self.applied_scan = info["scan"]
            side = {"left":"左环", "right":"右环", "none":"未判别"}[info["side"]]
            self.stage_label.setText(f"当前板端阶段：{info['stage']} · {STAGES[info['stage']]} · {side}")
            target = f"有效，偏差{info['deviation']:+.1f}像素，目标原图y={info['target_y']}" if info["valid"] else "无效"
            boundary = {"Left": "左边界", "Right": "右边界", "None": "正常中线"}.get(info.get("selected_boundary"), "未提供")
            straight_label = "入环前直行" if info["stage"] in (1,2) else "出口直行"
            left_label = "出口左转" if info["stage"]==6 else "左向路线"
            right_label = "出口右转" if info["stage"]==6 else "右向路线"
            route = {"left": left_label, "straight": straight_label, "right": right_label, "none": "正常中线"}.get(info.get("selected_route"))
            choice = f"{route}，参考{boundary}" if route else boundary
            candidate_counts = f"左候选{info.get('candidate_left_points', 0)}点 / 右候选{info.get('candidate_right_points', 0)}点"
            if info.get("selected_route") in ("left", "right", "straight"):
                candidate_counts += "（板端仅计算所选路线）"
            self.result_label.setText(f"板端中线{info['center_points']}点 · 特征辅助线{info['patch_points']}点 · 外环扫线{info['outer_points']}点\n"
                f"{candidate_counts} · 选择：{choice}\n"
                f"目标：{target}\n判断：{info['reason']}")
            held = "A沿用最后可靠坐标；" if info.get("a_held") else ""
            if info["p_held"]:held += "P沿用最后可靠坐标；"
            points = info["features"] if info["stage"]!=6 else {"出环V":info["features"]["OV"]}
            self.feature_label.setText(held + "  ".join(f"{k}={tuple(p) if p[0]>=0 else '未找到'}" for k,p in points.items()))
            self.status_label.setText(f"板端帧 {info['frame']} · 板端时间{info['timestamp_ms']}毫秒 · 阈值版本{info['revision']} · 普通/十字视觉暂停")
        elif line != "RING_CLOSED 2":
            raise ValueError("不支持的板端环岛协议，请更新main")

    def poll(self):
        now = time.monotonic()
        if self._pending and now-self._sent_at>3 or self.socket.state()!=QAbstractSocket.ConnectedState and now-self._connected_at>3:
            self.stop();self.status_label.setText("板端环岛回复超时，已断开；请检查板端main和网络。")
            return
        if self._ready and not self._pending:
            if self._drive_pending=="start":
                self._drive_pending=None
                self.start_cruise()  # 查询完成后再核对当前有效中线，失效即取消，不自动重试。
                if self._drive_pending is None:
                    self.cruise_status.setText("启动已取消：当前启动条件不满足，请核对后重新点击")
            elif self._apply_queued:
                self.apply()
            else:
                self._send("RING_GET")
        sequence, jpeg, _ = self.stream.latest(self.sequence)
        if jpeg is not None and self._ready and self.last_info is not None:
            image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
            if image is not None:
                self.sequence=sequence;self.last_image_at=now
                self.last_overlay=image;self.canvas.set_frame(image)
        if self.last_info is not None and now-self.last_frame_at>1.5:
            if self._drive and self._drive["running"]:self.stop_cruise()
            self._clear_result("板端帧超过1.5秒未更新")
        elif self.last_overlay is not None and now-self.last_image_at>1.5:
            self.last_overlay=None;self.canvas.set_frame(None)
        self._drive_controls()

    def save(self):
        if not self._ready or self.applied is None:
            return
        # 保存板端回读值；未应用的编辑值不能冒充板端参数。
        try:
            if PARAMETER_FILE.is_file():
                if PARAMETER_FILE.stat().st_size>20000:raise ValueError("原参数文件过大，未覆盖")
                previous=json.loads(PARAMETER_FILE.read_text())
                if not isinstance(previous,dict):raise ValueError("原参数文件格式不正确，未覆盖")
                if previous.get("version")==1:
                    raise ValueError("旧七阶段参数不能直接套用；请先重命名保留旧文件，再保存六阶段参数")
                if previous.get("version")!=2:raise ValueError("原参数文件版本不支持，未覆盖")
            PARAMETER_FILE.parent.mkdir(parents=True, exist_ok=True)
            data=json.dumps({"version":2,"values":self.applied,"scan":self.applied_scan},ensure_ascii=False,indent=2).encode()
            file=QSaveFile(str(PARAMETER_FILE))
            if not file.open(QIODevice.WriteOnly) or file.write(data)!=len(data) or not file.commit():raise OSError(file.errorString())
            self.status_label.setText("板端回读参数已保存到电脑："+str(PARAMETER_FILE))
        except (OSError, ValueError, TypeError) as exc:self.status_label.setText("保存失败："+str(exc))

    def load(self):
        if not self._ready:
            return
        try:
            if PARAMETER_FILE.stat().st_size>20000:raise ValueError("参数文件过大")
            data=json.loads(PARAMETER_FILE.read_text())
            if not isinstance(data,dict):raise ValueError("参数文件格式不正确")
            if data.get("version")==1:raise ValueError("旧七阶段参数不能直接套用；请按六阶段重新调参，原文件保留")
            if data.get("version")!=2:raise ValueError("参数文件版本不支持")
            values,scan=data["values"],data["scan"]
            self._check_values(values)
            if len(scan)!=3 or any(type(v) is not int for v in scan) or not (0<=scan[0]<=64 and 1<=scan[1]<=160 and 1<=scan[2]<=160):raise ValueError("扫线参数不正确")
            self._set_values(values)
            for spin,value in zip(self.scan_spins,scan):spin.setValue(value)
            self.status_label.setText("已读取到编辑区；点击应用到板端后才生效。")
        except (OSError, ValueError, KeyError, TypeError) as exc:self.status_label.setText("读取失败："+str(exc))

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)

    def changeEvent(self, event):
        if self.isMinimized():self.stop()
        super().changeEvent(event)
