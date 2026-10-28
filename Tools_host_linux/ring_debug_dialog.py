"""Independent second-level left-ring tuning window; no board writes or motor commands."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from PySide6.QtCore import QIODevice, QProcess, QSaveFile, Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from binary_stream import BinarySnapshotStream
from ring_debug_core import RingEngine, PARAMETERS, STAGES, PARAMETER_FILE, MINIMUMS

RULES = {
    1: "持续A→实时P补左边；A先不可见时沿用最后可靠坐标。P接近有效区下沿才进2。",
    2: "右边界实测起点→内V补右边；内V向下移动后进入3。",
    3: "继续连接内V；内V消失、外V向下移动后进入4。",
    4: "右边界实测起点→外V；外侧靠近再恢复后进入5。",
    5: "无断裂时普通扫线；外侧断裂时尝试连左上ROI角。外V近移后进入6。",
    6: "右V/断裂点→本帧左上白色出口；经过近端、右边界恢复后进入7。",
    7: "锁定右边界；见过内V且随后消失，双边恢复后回到0。",
}


class RingDebugDialog(QDialog):
    def __init__(self, canvas_class, parent=None):
        super().__init__(parent)
        self.setWindowTitle("左环岛分阶段调试")
        self.setWindowFlag(Qt.Window, True)
        self.resize(1200, 780)
        self.engine = None
        self.defaults = {}
        self.last_info = None
        self.last_overlay = None
        self.sequence = 0
        self.last_frame_at = 0.0
        self.received = 0
        self.started_at = 0.0
        self.stream = BinarySnapshotStream(self)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.poll)
        self.build_process = QProcess(self)
        self.build_process.finished.connect(self._built)
        self.build_process.errorOccurred.connect(self._build_error)

        layout = QVBoxLayout(self)
        note = QLabel("板端无损二值图 → 电脑运行同一份C++环岛算法。参数仅作用于本窗口；车辆主程序仍未接入环岛。\n"
                      "当前只调左环。输入约10帧/秒，为电脑接收时间；阶段时序效果需后续在板端全帧率验收。")
        note.setWordWrap(True)
        layout.addWidget(note)
        source = QHBoxLayout()
        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("板子IP或HTTP地址，例如 http://10.193.130.108:8080")
        self.connect_button = QPushButton("连接环岛调试画面")
        self.connect_button.clicked.connect(self.connect_source)
        self.stop_button = QPushButton("断开调试画面")
        self.stop_button.clicked.connect(self.stop)
        self.build_button = QPushButton("构建调试引擎")
        self.build_button.clicked.connect(self.build)
        for widget in (self.host_edit, self.connect_button, self.stop_button, self.build_button):
            source.addWidget(widget)
        source.setStretch(0, 1)
        layout.addLayout(source)
        self.status_label = QLabel("未连接")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        image = QWidget()
        image_layout = QVBoxLayout(image)
        self.stage_label = QLabel("当前识别阶段：—")
        self.stage_label.setStyleSheet("font-size:18px;font-weight:bold")
        image_layout.addWidget(self.stage_label)
        self.canvas = canvas_class("等待板端无损二值帧")
        image_layout.addWidget(self.canvas, 1)
        self.result_label = QLabel("中线 / 目标点：—")
        self.result_label.setWordWrap(True)
        image_layout.addWidget(self.result_label)
        self.feature_label = QLabel("特征点：—")
        self.feature_label.setWordWrap(True)
        image_layout.addWidget(self.feature_label)
        legend = QLabel("紫：左实测边界　青：右实测边界　绿：补线　红：中线　蓝：有效目标\n"
                        "黄点 A/P/IV/OV/IB/OB/X：入口/黑岛/内V/外V/内断裂/外断裂/出口。A*为沿用坐标；P实时。")
        legend.setWordWrap(True)
        image_layout.addWidget(legend)
        splitter.addWidget(image)

        side = QWidget()
        side.setMinimumWidth(380)
        controls = QVBoxLayout(side)
        base = QGroupBox("基础扫线（电脑副本，不下发）")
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
                spin = QSpinBox(); spin.setRange(MINIMUMS.get(key,1), maximum)
                spin.valueChanged.connect(self._dirty)
                form.addRow(caption, spin)
                self.spins[key] = spin
            rows.addLayout(form)
            rows.addStretch(1)
            scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(page)
            self.tabs.addTab(scroll, str(stage))
            self.tabs.setTabToolTip(stage - 1, f"阶段{stage}：{STAGES[stage]}")
        controls.addWidget(self.tabs, 1)
        hint = QLabel("参数页仅编辑；应用后从0重新识别。\n"
                      "像素按160×120原图；100毫米默认值尚待标定。")
        hint.setWordWrap(True)
        controls.addWidget(hint)
        self.apply_button = QPushButton("应用到本窗口并从0重新识别")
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
        self._load_engine()

    def _load_engine(self):
        try:
            self.engine = RingEngine()
            self.defaults = self.engine.values()
            self._set_values(self.defaults)
            self.apply_button.setText("应用到本窗口并从0重新识别")
            self.status_label.setText("C++引擎已就绪；填写板子地址后连接。")
        except (RuntimeError, OSError) as exc:
            self.status_label.setText(str(exc))
        ready = self.engine is not None
        for widget in (self.connect_button, self.apply_button, self.reset_button, self.save_button, self.load_button, self.tabs):
            widget.setEnabled(ready)
        self.build_button.setVisible(not ready)

    def _set_values(self, values):
        for key, spin in self.spins.items():
            spin.setValue(values[key])

    def _dirty(self, *_):
        if hasattr(self, "apply_button"):
            self.apply_button.setText("有修改：应用并从0重新识别")

    def apply(self):
        if self.engine is None:
            return False
        try:
            self.engine.configure({k: s.value() for k, s in self.spins.items()}, tuple(s.value() for s in self.scan_spins))
        except ValueError as exc:
            self.status_label.setText(str(exc))
            return False
        self.last_info = self.last_overlay = None
        self.canvas.set_frame(None)
        self.stage_label.setText("当前识别阶段：0 · 等待新的入口帧")
        self.result_label.setText("中线 / 目标点：等待新帧")
        self.feature_label.setText("特征点：—")
        self.apply_button.setText("应用到本窗口并从0重新识别")
        self.status_label.setText("已应用电脑调试参数，状态已清空；没有向板端写入参数。")
        return True

    def restore_defaults(self):
        self._set_values(self.defaults)
        self.apply()

    def connect_source(self):
        address = self.host_edit.text().strip()
        try:
            url = urlparse(address if "://" in address else "http://" + address)
            if url.scheme != "http" or not url.hostname or ":" in url.hostname or url.username or url.password or any(c.isspace() for c in address):
                raise ValueError("请填写板子IP或HTTP地址")
            endpoint = f"http://{url.hostname}:{url.port or 8080}/binary.pgm"
        except ValueError as exc:
            self.status_label.setText(str(exc)); return
        self.stop()
        if not self.apply():
            return
        self.sequence = self.received = 0
        self.started_at = self.last_frame_at = time.monotonic()
        self.stream.start(endpoint)
        self.timer.start()

    def stop(self):
        self.timer.stop()
        self.stream.stop()
        self.last_info = self.last_overlay = None
        self.canvas.set_frame(None)
        self.stage_label.setText("当前识别阶段：—（调试画面已断开）")
        self.result_label.setText("中线 / 目标点：—")
        self.feature_label.setText("特征点：—")
        self.status_label.setText("调试画面已断开；主窗口和车辆连接保持原样。")

    def poll(self):
        sequence, frame, status = self.stream.latest(self.sequence)
        now = time.monotonic()
        if frame is None:
            stale = now - self.last_frame_at > 1.5
            if stale or ("失败" in status or "拒绝" in status or "请更新" in status):
                self.last_info = self.last_overlay = None
                self.canvas.set_frame(None)
                self.stage_label.setText("当前识别阶段：—（无新帧）")
                self.result_label.setText("中线 / 目标点：不可用，等待新帧")
                self.feature_label.setText("特征点：—")
            self.status_label.setText("画面超过1.5秒未更新：" + status if stale else status)
            return
        self.sequence = sequence
        self.last_frame_at = now
        try:
            overlay, info = self.engine.process(frame, int(now * 1000))
        except (ValueError, RuntimeError) as exc:
            self.stop(); self.status_label.setText(str(exc)); return
        if not self.received:
            self.started_at = now
        self.received += 1
        self.last_info, self.last_overlay = info, overlay
        self.canvas.set_frame(overlay)
        stage = info["stage"]
        self.stage_label.setText(f"当前识别阶段：{stage} · {STAGES[stage]}")
        target = f"有效，偏差{info['deviation']:+.1f}像素，目标原图y={info['target_y']}" if info["valid"] else "无效"
        self.result_label.setText(f"中线{info['center_points']}点 · 补线{info['patch_points']}点\n目标：{target}\n判断：{info['reason']}")
        held = "A沿用最后可靠坐标；" if info.get("a_held") else ""
        self.feature_label.setText(held + "  ".join(f"{key}={tuple(point) if point[0] >= 0 else '未找到'}" for key, point in info["features"].items()))
        fps = (self.received - 1) / max(0.001, now - self.started_at)
        self.status_label.setText(f"电脑接收帧 {self.received} · {fps:.1f}帧/秒 · 仅本窗口计算，参数未下发")

    def save(self):
        if not self.apply():
            return
        try:
            PARAMETER_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps({"version": 1, "values": self.engine.values(), "scan": [s.value() for s in self.scan_spins]}, ensure_ascii=False, indent=2).encode()
            file = QSaveFile(str(PARAMETER_FILE))
            if not file.open(QIODevice.WriteOnly) or file.write(data) != len(data) or not file.commit():
                raise OSError(file.errorString())
            self.status_label.setText("调试参数已保存到电脑：" + str(PARAMETER_FILE))
        except OSError as exc:
            self.status_label.setText("保存失败：" + str(exc))

    def load(self):
        try:
            if PARAMETER_FILE.stat().st_size > 20000:
                raise ValueError("参数文件过大")
            data = json.loads(PARAMETER_FILE.read_text())
            if data.get("version") != 1:
                raise ValueError("参数文件版本不支持")
            values, scan = data["values"], data["scan"]
            if isinstance(values,dict) and set(values)==set(self.spins)-{"p_exit_margin","p_track_step"}:
                values={**self.defaults,**values}  # 兼容上一个26字段版本，其余用户数值保持原样。
            self.engine.configure(values, scan)
            self._set_values(values)
            for spin, value in zip(self.scan_spins, scan):
                spin.setValue(value)
            self.apply()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status_label.setText("读取失败：" + str(exc))

    def build(self):
        if self.build_process.state() != QProcess.NotRunning:
            return
        self.build_button.setEnabled(False)
        self.status_label.setText("正在构建电脑C++调试引擎，不影响板端程序…")
        self.build_process.start(sys.executable, [str(Path(__file__).with_name("ring_debug_core.py")), "--build"])

    def _built(self, code, _status):
        self.build_button.setEnabled(True)
        if code:
            self.status_label.setText("构建失败：" + bytes(self.build_process.readAllStandardError()).decode(errors="replace")[-1500:])
        else:
            self._load_engine()

    def _build_error(self, _error):
        self.build_button.setEnabled(True)
        self.status_label.setText("构建无法启动：" + self.build_process.errorString())

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)
