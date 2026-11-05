"""Independent video-only bypass debugger. Opening it never acquires a board socket."""
from __future__ import annotations
import math
import os
import sys
import cv2
from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QTabWidget,
    QLabel, QListWidget, QMessageBox, QPushButton, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget)
from board_debug_core import BoardEngine, DATA, PARAMETERS, REASONS, STAGES, camera_binary
from board_live_panel import BoardLivePanel
from host_paths import recording_directory

class BoardDebugDialog(QDialog):
    def __init__(self, canvas_class, parent=None):
        super().__init__(parent)
        self.setWindowTitle("目标板绕障分阶段调试 · 实时巡航 / 录像回放")
        self.setWindowFlag(Qt.Window, True); self.resize(1120,760)
        self.engine = self.capture = None
        self.index = -1; self.count = 0; self.fps = 0; self.target = None; self.dirty = False
        self.last_info = None; self.path = ""
        self.timer = QTimer(self); self.timer.timeout.connect(self.advance)
        self.replay_timer = QTimer(self); self.replay_timer.timeout.connect(self.replay_chunk)
        self.builder = QProcess(self); self.builder.finished.connect(self.built)
        self.builder.errorOccurred.connect(self.build_error)
        root=QVBoxLayout(self);self.tabs=QTabWidget()
        self.live=BoardLivePanel(canvas_class,self)
        offline=QWidget();layout=QVBoxLayout(offline)
        self.tabs.addTab(self.live,"板端实时 / 巡航 / 录制")
        self.tabs.addTab(offline,"离线录像回放");root.addWidget(self.tabs)
        if sys.platform == "win32":
            self.tabs.setTabEnabled(1, False)
            self.tabs.setTabToolTip(1, "Windows 包保留全部板端实时功能，不包含 Linux 本机 C++ 绕障重算。")
        self.tabs.currentChanged.connect(self.mode_changed)
        note = QLabel("独立的 C++ 视觉状态机实验：录像回放 / 逐帧 / 阈值调节。\n"
                      "手动选择绕行方向；绿框=稳定底座，橙框=本帧近端裁切候选。视觉完成仍需整车净空与里程验证。")
        note.setWordWrap(True); layout.addWidget(note)
        toolbar = QHBoxLayout()
        self.open_button = QPushButton("打开绕障录像"); self.open_button.clicked.connect(self.open_video)
        self.build_button = QPushButton("构建绕障引擎"); self.build_button.clicked.connect(self.build)
        self.direction = QComboBox(); self.direction.addItems(["左绕（本次真实录像）", "右绕（目前仅镜像检查）"])
        self.direction.currentIndexChanged.connect(self.mark_dirty)
        for widget in (self.open_button,self.build_button,self.direction): toolbar.addWidget(widget)
        toolbar.addStretch(); layout.addLayout(toolbar)
        self.status = QLabel("先打开未叠加扫线的原始录像；与普通扫线、环岛窗口独立。")
        self.status.setWordWrap(True); layout.addWidget(self.status)
        splitter = QSplitter(Qt.Horizontal)
        left = QWidget(); rows = QVBoxLayout(left)
        self.stage_label = QLabel(STAGES[0]); self.stage_label.setStyleSheet("font-size:20px;font-weight:bold")
        rows.addWidget(self.stage_label)
        self.canvas = canvas_class("等待绕障录像"); rows.addWidget(self.canvas,1)
        self.evidence = QLabel("底座 / 切换证据：—"); self.evidence.setWordWrap(True); rows.addWidget(self.evidence)
        self.slider = QSlider(Qt.Horizontal); self.slider.setEnabled(False)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.sliderReleased.connect(lambda: self.seek(self.slider.value()))
        rows.addWidget(self.slider)
        playback = QHBoxLayout()
        self.previous = QPushButton("上一帧"); self.previous.clicked.connect(lambda: self.seek(self.index-1))
        self.play = QPushButton("播放"); self.play.clicked.connect(self.toggle_play)
        self.next = QPushButton("下一帧"); self.next.clicked.connect(self.step)
        self.restart = QPushButton("从头重置"); self.restart.clicked.connect(lambda: self.seek(0))
        self.position = QLabel("—")
        for widget in (self.previous,self.play,self.next,self.restart,self.position):playback.addWidget(widget)
        rows.addLayout(playback); splitter.addWidget(left)
        right = QWidget(); controls = QVBoxLayout(right)
        self.stages = QListWidget(); self.stages.addItems(STAGES); controls.addWidget(self.stages)
        rules = QLabel("阶段切换条件\n"
            "0→1：同一底座连续稳定确认。\n1→2：底座下沿到开始绕行行号。\n"
            "2→3：底座在绕行反侧，且到近端。\n3→4：同一底座连续触及89行，逐步缩至末梢，再离开有效区。\n"
            "4→5：道路在55/85行居中、方向接近直行，并连续保持。\n"
            "中途换目标、无离场证据便丢失或断帧：进入待检查，重置后再试。")
        rules.setWordWrap(True); controls.addWidget(rules)
        form = QFormLayout(); self.spins = {}
        for key, caption, low, high, default in PARAMETERS:
            spin=QSpinBox();spin.setRange(low,high);spin.setValue(default)
            spin.valueChanged.connect(self.mark_dirty);self.spins[key]=spin;form.addRow(caption,spin)
        controls.addLayout(form)
        self.apply_button = QPushButton("应用参数并重算到当前帧"); self.apply_button.clicked.connect(self.apply)
        controls.addWidget(self.apply_button)
        hint = QLabel("行号均为160×120原图坐标。蓝横线=开始/近端行；绿短线=道路居中几何检查，非绕行规划中线。\n"
                      "回退或拖动时会从头重算，阶段不会沿用未来帧。参数只在本窗口内生效。")
        hint.setWordWrap(True); controls.addWidget(hint); controls.addStretch()
        splitter.addWidget(right);splitter.setSizes([740,380]);layout.addWidget(splitter,1)
        self.controls()

    def controls(self):
        ready = self.capture is not None and self.engine is not None and self.target is None and not self.dirty
        for widget in (self.previous,self.play,self.next,self.restart,self.slider):widget.setEnabled(ready)
        busy = self.target is not None or self.builder.state()!=QProcess.NotRunning
        self.open_button.setEnabled(not busy); self.build_button.setEnabled(not busy and self.engine is None)
        self.direction.setEnabled(not busy)
        for spin in self.spins.values():spin.setEnabled(not busy)
        self.apply_button.setEnabled(self.engine is not None and not busy)

    def is_building(self):
        return self.builder.state()!=QProcess.NotRunning

    def mark_dirty(self, *_):
        self.pause(); self.dirty=True
        self.status.setText("参数有修改；点击应用后从头重算到当前帧。"); self.controls()

    def configure(self):
        self.engine.configure(right=self.direction.currentIndex()==1, **{k:s.value() for k,s in self.spins.items()})
        self.dirty=False

    def open_video(self):
        path,_=QFileDialog.getOpenFileName(self,"打开未叠加的绕障录像",str(recording_directory()),"录像 (*.avi *.mp4 *.mkv)")
        if path:self.load_video(path)

    def load_video(self,path):
        self.tabs.setCurrentIndex(1)
        self.pause();self.replay_timer.stop();self.target=None
        capture=cv2.VideoCapture(str(path))
        try:
            fps=capture.get(cv2.CAP_PROP_FPS);count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not capture.isOpened() or not math.isfinite(fps) or not 4 <= fps <= 200 or count<1:
                raise ValueError("录像无效，或帧率不在4～200范围（状态机要求帧间隔不超过250毫秒）。")
            ok,frame=capture.read()
            if not ok:raise ValueError("无法读取第一帧")
            camera_binary(frame)
            if self.engine is None:self.engine=BoardEngine()
            self.configure()
        except (ValueError,RuntimeError,OSError) as exc:
            capture.release();self.fail(str(exc));return
        if self.capture is not None:self.capture.release()
        self.capture=capture;self.path=str(path);self.count=count;self.fps=fps
        self.slider.setRange(0,count-1);self.seek(0)

    def apply(self):
        self.pause()
        try:self.configure()
        except ValueError as exc:self.fail(str(exc));return
        if self.capture is not None:self.seek(max(0,self.index))
        else:self.controls()

    def seek(self,index):
        if self.capture is None or self.engine is None or self.dirty:return
        self.pause();self.replay_timer.stop();self.engine.reset()
        # Reopen instead of relying on codec keyframe seeking for a stateful replay.
        self.capture.release();self.capture=cv2.VideoCapture(self.path)
        self.index=-1;self.target=max(0,min(index,self.count-1));self.replay_timer.start(0);self.controls()

    def read_frame(self):
        ok,frame=self.capture.read()
        if not ok:raise ValueError("录像提前结束或当前帧损坏，已暂停。")
        binary=camera_binary(frame);number=self.index+1
        overlay,info=self.engine.process(binary,1+round(number*1000/self.fps))
        self.index=number;self.last_info=info;self.canvas.set_frame(overlay)
        self.stage_label.setText(STAGES[info["stage"]]);self.stages.setCurrentRow(info["stage"])
        self.evidence.setText(f"{REASONS.get(info['reason'],info['reason'])}\n"
            f"锁定目标 {info['target_id']} · 本帧检测ID {info['id']} · 底座 {'有' if info['observed'] else '无'} · 稳定 {bool(info['confirmed'] and info['observed'])} · "
            f"近端离场证据 {bool(info['edge_evidence'])} · 道路居中 {bool(info['road_centered'])}")
        self.slider.setValue(number);self.position.setText(f"{number+1}/{self.count}帧 · {number/self.fps:.2f}秒")
        self.status.setText(self.path + (" · 正在从头重算" if self.target is not None else ""))

    def replay_chunk(self):
        try:
            for _ in range(20):
                if self.target is None or self.index>=self.target:break
                self.read_frame()
            if self.index>=self.target:
                self.target=None;self.replay_timer.stop();self.status.setText(self.path);self.controls()
        except (ValueError,RuntimeError) as exc:self.fail(str(exc))

    def step(self):
        self.pause();self.advance()

    def advance(self):
        if self.capture is None or self.target is not None or self.dirty:return
        if self.index>=self.count-1:self.pause();return
        try:self.read_frame()
        except (ValueError,RuntimeError) as exc:self.fail(str(exc))

    def toggle_play(self):
        if self.timer.isActive():self.pause()
        elif self.capture is not None and self.target is None and not self.dirty:
            self.timer.start(max(1,round(1000/self.fps)));self.play.setText("暂停")

    def pause(self):
        self.timer.stop();self.play.setText("播放")

    def fail(self,message):
        self.pause();self.replay_timer.stop();self.target=None
        self.status.setText(message);self.controls()

    def build(self):
        self.pause();self.status.setText("正在构建独立C++绕障引擎…")
        self.builder.setProgram(sys.executable)
        self.builder.setArguments(["-B",os.path.join(os.path.dirname(__file__),"board_debug_core.py"),"--build"])
        self.builder.start();self.controls()

    def built(self,code,_):
        self.status.setText("构建完成，请打开绕障录像。" if code==0 else
                            f"构建失败，请查看 {DATA / 'board-build.log'}")
        self.controls()

    def build_error(self,_):
        self.status.setText("无法启动构建进程："+self.builder.errorString());self.controls()

    def closeEvent(self,event):
        if self.builder.state()!=QProcess.NotRunning:
            QMessageBox.information(self,"正在构建","请等待引擎构建完成后关闭窗口。");event.ignore();return
        self.pause();self.replay_timer.stop();self.target=None
        self.live.stop()
        if self.capture is not None:self.capture.release();self.capture=None
        # Keep the loaded library until app exit; rebuilding an already-loaded .so requires restart.
        if self.engine is not None:self.engine.reset()
        self.index=-1;self.last_info=None;self.canvas.set_frame(None)
        self.stage_label.setText(STAGES[0]);self.evidence.setText("底座 / 切换证据：—")
        self.position.setText("—");self.status.setText("录像已关闭，请重新打开绕障录像。")
        self.controls();super().closeEvent(event)

    def mode_changed(self,index):
        if index==1:self.live.stop()
        else:
            self.pause();self.replay_timer.stop();self.target=None;self.controls()

    def hideEvent(self,event):
        self.live.stop();self.pause();super().hideEvent(event)

    def changeEvent(self,event):
        if self.isMinimized():self.live.stop();self.pause()
        super().changeEvent(event)
