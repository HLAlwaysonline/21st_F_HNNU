"""Board-computed bypass preview/cruise, with a single owned image feed and recording."""
from __future__ import annotations
from datetime import datetime
import json
import math
from pathlib import Path
import time
from urllib.parse import urlparse
import cv2
import numpy as np
from PySide6.QtCore import Qt,QTimer,Signal
from PySide6.QtGui import QKeySequence,QShortcut
from PySide6.QtNetwork import QAbstractSocket,QTcpSocket
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QLineEdit,
    QPushButton,QSpinBox,QComboBox,QFileDialog,QScrollArea,QTabWidget)
from mjpeg_stream import MjpegStream
from board_debug_core import PARAMETERS,STAGES,REASONS

DATA=Path("/home/hl/05_AI/01_codex/03_Data/目标板绕行_20261101/实时巡航_20261102")
LIVE_PARAMETERS=PARAMETERS+(("vehicle_width_mm","车身最宽处含轮胎（毫米；0未标定）",0,600,0),
                            ("margin_mm","每侧额外余量（毫米；需实测）",0,150,0),
                            ("angle_deg","四点绕出 / 回归角度（度）",5,75,45),
                            ("out_cm","P0→P1 实际段长（厘米）",5,150,20),
                            ("pass_cm","P1→P2 实际段长（厘米）",5,200,30),
                            ("return_cm","P2→P3 实际段长（厘米）",5,150,20))
KEYS=[p[0] for p in LIVE_PARAMETERS]+["right","plan_mode"]
ROUTE_REASONS={
    "VEHICLE_WIDTH_REQUIRED":"车宽未标定，遇板后停车",
    "WIDTH_OR_OBSTACLE_BLOCKED":"前方横向空间不足或路线碰黑",
    "NO_SIDE_ROUTE":"指定侧没有可靠绕行路线",
    "PASS_CLEARANCE_UNVERIFIED":"尚未核验车尾通过距离，停在回归前",
    "EPISODE_COMPLETE_STOP":"本轮视觉完成，停车等待人工确认",
    "STATE_UNCERTAIN":"状态证据不足，停车后重置",
    "NO_ROAD":"本帧未找到道路",
    "BYPASS_LEFT":"沿当前左侧边界绕行",
    "BYPASS_RIGHT":"沿当前右侧边界绕行",
    "CENTER_BLOCKED":"道路中线被目标板或黑区阻断",
    "PLAN_WAIT_TARGET":"四点规划：等待本帧稳定底座",
    "PLAN_WAIT_ROW":"四点规划：底座尚未到指定行",
    "FOUR_POINT_PREVIEW_ONLY":"四点路径已生成供查看，尚未接到点控制",
}
PLAN_REASONS={"WAIT_NEAR_BASE":"等待底座到达指定行",
    "PLAN_LOCAL_TANGENT_ONLY":"按本帧近端赛道方向生成，弯道回归仍需验证",
    "PLAN_END_OFFSET":"绕出与回归段长不同，P3没有回到参考线上",
    "PLAN_NO_GROUND_REFERENCE":"局部四点已生成，缺少可靠道路方向，暂不叠加相机画面",
    "PLAN_PROJECTION_UNAVAILABLE":"局部四点已生成，相机投影不可用"}

def checked_values(values):
    if not isinstance(values,dict) or set(values)!=set(KEYS) or any(
        type(values[k]) is not int or not lo<=values[k]<=hi for k,_,lo,hi,_ in LIVE_PARAMETERS
    ) or any(type(values[k]) is not int or values[k] not in (0,1) for k in ("right","plan_mode")) or values["near_y"]>=values["side_y"]:
        raise ValueError("板端绕障参数无效")
    return values

class BoardLivePanel(QWidget):
    connection_active=Signal(bool)
    def __init__(self,canvas_class,parent=None,debug_port=8091,image_port=8081):
        super().__init__(parent)
        self.debug_port,self.image_port=debug_port,image_port
        self.stream=MjpegStream();self.socket=QTcpSocket(self)
        self.socket.connected.connect(lambda:self.send("BYPASS_OPEN"))
        self.socket.readyRead.connect(self.read_lines)
        self.socket.disconnected.connect(self.disconnected)
        self.socket.errorOccurred.connect(self.error)
        self.timer=QTimer(self);self.timer.setInterval(100);self.timer.timeout.connect(self.poll)
        self._owns_connection=False;self.ready=False;self.pending=False;self.poll_pending=False;self.drive_pending=False
        self.buffer=bytearray();self.revision=0;self.applied=None;self.last_info=None;self.drive=None
        self.sequence=0;self.last_frame=-1;self.frame_at=self.image_at=0.;self.sent_at=self.connected_at=0.
        self.overlay=None;self.writer=None;self.log=None;self.recorded=0;self.record_size=None
        layout=QVBoxLayout(self)
        note=QLabel("板端独立绕障调试：接管调试画面后暂停主窗口与环岛取流。连接不会启动巡航。\n"
                    "方向手动指定；车宽0表示未标定，遇板后拒绝绕行。曲线路线与整车通过仍需实车验证。")
        note.setWordWrap(True);layout.addWidget(note)
        source=QHBoxLayout();self.host_edit=QLineEdit();self.host_edit.setPlaceholderText("板子IP或HTTP地址")
        self.connect_button=QPushButton("连接实时绕障画面");self.connect_button.clicked.connect(self.connect_source)
        self.disconnect_button=QPushButton("断开并停车");self.disconnect_button.clicked.connect(self.stop)
        for w in (self.host_edit,self.connect_button,self.disconnect_button):source.addWidget(w)
        layout.addLayout(source)
        self.status=QLabel("未连接；需要更新到支持四点规划的板端程序");self.status.setWordWrap(True);layout.addWidget(self.status)
        actions=QHBoxLayout()
        self.start_button=QPushButton("启动绕障巡航");self.start_button.clicked.connect(self.start_cruise)
        self.stop_button=QPushButton("停止巡航（空格 / Esc）");self.stop_button.clicked.connect(self.stop_cruise)
        self.record_button=QPushButton("录制实时画面");self.record_button.clicked.connect(self.toggle_recording)
        for w in (self.start_button,self.stop_button,self.record_button):actions.addWidget(w)
        layout.addLayout(actions)
        self.start_hint=QLabel();self.start_hint.setWordWrap(True);layout.addWidget(self.start_hint)
        self.record_label=QLabel("录像：未录制");self.record_label.setWordWrap(True);layout.addWidget(self.record_label)
        self.drive_label=QLabel("等待板端巡航能力和已应用档位回读");self.drive_label.setWordWrap(True);layout.addWidget(self.drive_label)
        body=QHBoxLayout();left=QVBoxLayout();self.stage_label=QLabel("板端阶段：—");left.addWidget(self.stage_label)
        self.views=QTabWidget();self.canvas=canvas_class("等待板端绕障画面")
        self.plan_canvas=canvas_class("选择四点路径预览，等待底座到指定行")
        self.views.addTab(self.canvas,"实时画面");self.views.addTab(self.plan_canvas,"四点示意（非实车定位）")
        left.addWidget(self.views,1)
        self.plan_label=QLabel("四点：尚未生成");self.plan_label.setWordWrap(True);left.addWidget(self.plan_label)
        self.result_label=QLabel("路线：—");self.result_label.setWordWrap(True);left.addWidget(self.result_label)
        body.addLayout(left,2);form=QFormLayout();self.spins={}
        self.plan_mode=QComboBox();self.plan_mode.addItems(["原边界偏移巡航","四点路径预览（暂不驱动车辆）"])
        form.addRow("调试步骤",self.plan_mode);self.plan_mode.currentIndexChanged.connect(self.dirty)
        self.direction=QComboBox();self.direction.addItems(["左绕","右绕（真实录像待验证）"]);form.addRow("人工指定方向",self.direction)
        self.direction.currentIndexChanged.connect(self.dirty)
        for k,title,lo,hi,value in LIVE_PARAMETERS:
            spin=QSpinBox();spin.setRange(lo,hi);spin.setValue(value);spin.valueChanged.connect(self.dirty)
            self.spins[k]=spin;form.addRow(title,spin)
        self.apply_button=QPushButton("应用到板端并重置状态");self.apply_button.clicked.connect(self.apply)
        form.addRow(self.apply_button)
        hint=QLabel("巡航沿用遥控页已应用的二档参数；参数变更先停车。\n"
                    "关闭、切换录像页、最小化、断连、视觉失效均停止；重新连接需手动启动。\n"
                    "录制保存带标注画面及旁边的遥测日志，两路到达时间并非严格逐帧同步。")
        hint.setWordWrap(True);form.addRow(hint)
        parameters=QWidget();parameters.setLayout(form);scroll=QScrollArea();scroll.setWidgetResizable(True)
        scroll.setWidget(parameters);body.addWidget(scroll,1);layout.addLayout(body,1)
        for key in ("Space","Escape"):
            shortcut=QShortcut(QKeySequence(key),self);shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.stop_cruise)
        self.controls()

    def values(self):
        return {**{k:s.value() for k,s in self.spins.items()},"right":self.direction.currentIndex(),
            "plan_mode":self.plan_mode.currentIndex()}

    def controls(self):
        now=time.monotonic();current=bool(self.ready and self.last_info and self.applied==self.values()
            and self.last_info["valid"] and now-self.frame_at<.5 and now-self.image_at<.5)
        drive=self.drive or {};running=drive.get("running",False)
        self.start_button.setEnabled(bool(current and drive.get("supported") and drive.get("powered")
            and not running and not self.drive_pending and not self.pending and not self.plan_mode.currentIndex()))
        self.stop_button.setEnabled(self.ready)
        self.record_button.setEnabled(self.writer is not None or self.ready and self.overlay is not None and now-self.image_at<.5)
        self.apply_button.setEnabled(self.ready and not running and not self.drive_pending and not self.pending)
        for w in (*self.spins.values(),self.direction,self.plan_mode):w.setEnabled(not running and not self.drive_pending)
        if not self.ready:reason="请先连接实时绕障画面"
        elif self.pending or self.drive_pending:reason="等待板端确认操作"
        elif running:reason="绕障巡航运行中"
        elif not self.last_info:reason="等待当前参数对应的板端新帧"
        elif self.applied!=self.values():reason="参数已修改，请应用到板端并重置状态"
        elif self.plan_mode.currentIndex():reason="四点规划预览：只显示路径，尚未接入P1/P2/P3到点控制"
        elif not self.last_info["valid"]:
            route=self.last_info["route_reason"];reason="禁止启动："+ROUTE_REASONS.get(route,route)
        elif now-self.frame_at>=.5 or now-self.image_at>=.5:reason="禁止启动：等待新鲜的板端状态和实时画面"
        elif not drive.get("supported"):reason="禁止启动：板端不支持绕障巡航"
        elif not drive.get("powered"):reason="禁止启动：板端当前为无动力联调模式"
        else:reason="路线有效，可手动启动绕障巡航"
        self.start_hint.setText(reason);self.start_button.setToolTip(reason)

    def dirty(self,*_):
        if self.drive and self.drive["running"]:self.stop_cruise()
        self.controls()

    def connect_source(self):
        try:
            address=self.host_edit.text().strip();url=urlparse(address if "://" in address else "http://"+address)
            if url.scheme!="http" or not url.hostname or ":" in url.hostname or url.username or url.password or any(c.isspace() for c in address):
                raise ValueError("请输入板子IP或HTTP地址")
        except ValueError as exc:self.status.setText(str(exc));return
        self.stop();self.host=url.hostname;self._owns_connection=True;self.connection_active.emit(True)
        self.connected_at=time.monotonic();self.socket.connectToHost(self.host,self.debug_port)
        self.timer.start();self.status.setText("正在连接独立绕障调试；主窗口图像已暂停")

    def send(self,command):
        self.socket.write((command+"\n").encode("ascii"))
        # 只读查询不锁住操作按钮；查询回复也不能确认正在进行的参数/巡航操作。
        if command=="BYPASS_GET":self.poll_pending=True
        else:self.pending=True
        self.sent_at=time.monotonic()

    def apply(self):
        if not self.apply_button.isEnabled():return
        try:v=checked_values(self.values())
        except ValueError as exc:self.status.setText(str(exc));return
        self.stop_recording();self.last_info=None;self.applied=None
        self.plan_canvas.set_frame(None);self.plan_label.setText("等待新参数对应的四点路径")
        self.send("BYPASS_SET 2 "+" ".join(str(v[k]) for k in KEYS));self.controls()

    def show_plan(self,data):
        if not isinstance(data,dict) or any(type(data[k]) is not bool for k in ("generated","projected","current_frame_only")):
            raise ValueError("四点路径字段无效")
        if not isinstance(data["reason"],str) or data["origin"]!="visible_near_road" or not data["current_frame_only"]:
            raise ValueError("四点路径参考系无效")
        points=data["points_mm"]
        if not isinstance(points,list) or len(points)!=(4 if data["generated"] else 0):raise ValueError("四点数目无效")
        if not points:
            self.plan_canvas.set_frame(None);self.plan_label.setText("四点：等待底座稳定到达指定行");return
        if any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>10000 for v in p) for p in points):
            raise ValueError("四点坐标无效")
        points=np.array(points,np.float64)
        image=np.full((360,400,3),245,np.uint8)
        low=np.minimum(points.min(axis=0),[-100,0]);high=np.maximum(points.max(axis=0),[100,100])
        scale=min(320/(high[0]-low[0]),260/(high[1]-low[1]))
        pixels=np.column_stack((40+(points[:,0]-low[0])*scale,310-(points[:,1]-low[1])*scale)).astype(int)
        for i in range(1,4):
            a,b=tuple(pixels[i-1]),tuple(pixels[i]);cv2.line(image,a,b,(200,0,200),2)
        for i,p in enumerate(pixels):
            cv2.circle(image,tuple(p),4,(200,0,200),-1);cv2.putText(image,f"P{i}",tuple(p+[6,-6]),cv2.FONT_HERSHEY_SIMPLEX,.5,(40,40,40),1)
        cv2.putText(image,"LOCAL PLAN ONLY - NOT VEHICLE POSE",(10,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(30,30,130),1)
        cv2.putText(image,"x: right    y: forward    unit: mm",(10,345),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,40,40),1)
        self.plan_canvas.set_frame(image)
        coords="  ".join(f"P{i}({p[0]/10:+.1f}, {p[1]/10:.1f})" for i,p in enumerate(points))
        lengths=[float(np.linalg.norm(points[i]-points[i-1]))/10 for i in range(1,4)]
        self.plan_label.setText(f"{coords} 厘米\n三段实际长度："+" / ".join(f"{v:.1f}" for v in lengths)+
            "厘米；允许越出白色赛道。\n"+PLAN_REASONS.get(data["reason"],data["reason"])+
            "；P0为可见近端参考点，每帧重算，不代表车轴定位或已经到点。")

    def start_cruise(self):
        self.controls()
        if not self.start_button.isEnabled():return
        self.drive_pending=True;self.send("BYPASS_CRUISE 1");self.controls()

    def stop_cruise(self):
        if self.socket.state()==QAbstractSocket.ConnectedState:
            self.drive_pending=True;self.send("BYPASS_CRUISE 0");self.socket.flush()
        self.controls()

    def read_lines(self):
        self.buffer.extend(bytes(self.socket.readAll()))
        if len(self.buffer)>65536:self.stop();self.status.setText("板端数据过长，已断开");return
        while b"\n" in self.buffer:
            line,_,rest=self.buffer.partition(b"\n");self.buffer=bytearray(rest)
            try:self.line(line.decode("ascii").strip())
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                self.stop();self.status.setText("板端绕障数据无效："+str(exc));return

    def drive_state(self,data):
        if not isinstance(data,dict) or any(type(data[k]) is not bool for k in ("supported","running","powered")):
            raise ValueError("巡航能力字段无效")
        if type(data["speed_mps"]) not in (float,int) or not math.isfinite(data["speed_mps"]) or not 0<=data["speed_mps"]<=7:
            raise ValueError("巡航速度无效")
        if not isinstance(data["reason"],str) or any(type(data[k]) is not int for k in ("left_pwm","right_pwm")):
            raise ValueError("巡航输出字段无效")
        self.drive=data
        state="运行中" if data["running"] else {
            "stopped":"已停车","vision":"路线失效，已停车","disarmed":"已停车",
            "control_not_ready":"等待控制采样","drive_disabled":"当前板端仅联调，动力关闭",
            "gear_uncalibrated":"二档未标定或未选中，请先在遥控页标定二档",
            "vision_source":"等待本窗口的新视觉帧","unsupported":"当前板端没有绕障巡航接口",
            "busy":"请先停止其他电机控制模式","ring_timeout":"调试心跳超时，已停车",
        }.get(data["reason"],data["reason"])
        self.drive_label.setText(f"板端：{state} · 基础目标 {data['speed_mps']:.3f}米/秒 · PWM {data['left_pwm']}/{data['right_pwm']}")
        if data.get("yaw_valid") is True and type(data.get("yaw_dps")) in (int,float) and math.isfinite(data["yaw_dps"]):
            self.drive_label.setText(self.drive_label.text()+f" · Z角速度 {data['yaw_dps']:+.1f}°/秒")

    def line(self,line):
        if line=="BOARDVISION 5":return
        if line.startswith("BYPASS 2 ") or line=="BYPASS_WAIT 2":self.poll_pending=False
        else:self.pending=False
        if line.startswith("ERR "):
            self.stop();self.status.setText("板端拒绝请求："+line+"；旧main需要更新，二档需已标定");return
        if line.startswith("BYPASS_CONFIG 2 "):
            data=json.loads(line[16:]);v=checked_values(data["values"])
            if type(data["revision"]) is not int or data["revision"]<1:raise ValueError("版本无效")
            opening=not self.ready
            self.revision=data["revision"];self.applied=None;self.last_info=None
            self.sequence=0 if opening else self.stream.latest(self.sequence)[0]
            self.image_at=self.frame_at=0.;self.overlay=None;self.canvas.set_frame(None)
            self.plan_canvas.set_frame(None);self.plan_label.setText("等待本帧四点路径")
            for k,s in self.spins.items():s.setValue(v[k])
            self.direction.setCurrentIndex(v["right"]);self.plan_mode.setCurrentIndex(v["plan_mode"]);self.ready=True;self.drive_state(data["drive"])
            if opening:self.stream.start(f"http://{self.host}:{self.image_port}/stream")
            self.status.setText("模式已确认，等待板端实际应用的新帧")
        elif line.startswith("BYPASS_DRIVE 2 "):
            self.drive_pending=False;self.drive_state(json.loads(line[15:]))
        elif line=="BYPASS_WAIT 2":self.status.setText("等待板端绕障帧")
        elif line.startswith("BYPASS 2 "):
            data=json.loads(line[9:]);v=checked_values(data["values"])
            if data["source"]!="board" or data["revision"]!=self.revision or type(data["stage"]) is not int or not 0<=data["stage"]<7:
                raise ValueError("结果来源、阶段或版本不匹配")
            if type(data["frame"]) is not int or data["frame"]<1 or type(data["valid"]) is not bool:
                raise ValueError("帧号或有效性错误")
            if type(data["deviation"]) not in (int,float) or not math.isfinite(data["deviation"]) or abs(data["deviation"])>160:
                raise ValueError("路径偏差无效")
            if data["frame"]<self.last_frame:raise ValueError("板端帧号倒退")
            if data["frame"]!=self.last_frame:self.frame_at=time.monotonic();self.last_frame=data["frame"]
            self.show_plan(data["plan"])
            self.last_info=data;self.applied=v;self.drive_state(data["drive"])
            if not data["valid"] and self.drive["running"] and not self.drive_pending:self.stop_cruise()
            self.stage_label.setText(("视觉观察阶段（不代表到点）：" if v["plan_mode"] else "板端阶段：")+STAGES[data["stage"]])
            self.result_label.setText(f"锁定目标 {data['target_id']} · 路线 {'有效' if data['valid'] else '无效'} · 偏差 {data['deviation']:+.1f}像素\n"
                f"{REASONS.get(data['reason'],data['reason'])} · {ROUTE_REASONS.get(data['route_reason'],data['route_reason'])}")
            self.status.setText(f"板端帧 {data['frame']} · 参数版本 {self.revision} · 主窗口取流已暂停")
        elif line!="BYPASS_CLOSED 2":raise ValueError("板端程序版本不匹配，请更新本轮main并重启上位机")
        self.controls()

    def poll(self):
        now=time.monotonic()
        if (self.pending or self.poll_pending) and now-self.sent_at>3 or not self.ready and now-self.connected_at>3:
            self.stop();self.status.setText("绕障连接超时，已停止");return
        if self.ready and not self.pending and not self.poll_pending:self.send("BYPASS_GET")
        sequence,jpeg,_=self.stream.latest(self.sequence)
        if jpeg is not None and self.ready and self.last_info:
            image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
            if image is not None and image.shape[:2]==(120,160):
                self.sequence=sequence;self.overlay=image;self.image_at=now;self.canvas.set_frame(image)
                self.write_recording(image)
        if self.ready and ((self.frame_at and now-self.frame_at>.5) or (self.image_at and now-self.image_at>.5)):
            self.stop_recording()
            if self.drive and self.drive["running"] and not self.drive_pending:self.stop_cruise()
        self.controls()

    def toggle_recording(self):
        if self.writer is not None:self.stop_recording();return
        DATA.mkdir(parents=True,exist_ok=True)
        path,_=QFileDialog.getSaveFileName(self,"保存绕障实时录像",str(DATA/("bypass_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".avi")),"AVI (*.avi)")
        if path:self.start_recording(path)

    def start_recording(self,path):
        if not self.ready or self.overlay is None or time.monotonic()-self.image_at>.5:return
        self.stop_recording();path=Path(path)
        if path.exists() or path.with_suffix(".jsonl").exists():
            self.status.setText("录像或同名遥测日志已存在，请换一个文件名");return
        h,w=self.overlay.shape[:2];writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(w,h))
        if not writer.isOpened():writer.release();self.status.setText("无法创建录像");return
        try:self.log=path.with_suffix(".jsonl").open("x")
        except OSError as exc:writer.release();self.status.setText("无法创建遥测日志："+str(exc));return
        self.writer=writer;self.record_path=str(path);self.record_size=(w,h);self.recorded=0;self.record_button.setText("停止录制")
        self.write_recording(self.overlay);self.controls()

    def write_recording(self,image):
        if self.writer is None:return
        try:
            if (image.shape[1],image.shape[0])!=self.record_size:raise ValueError("画面尺寸改变")
            self.writer.write(image);self.recorded+=1
            self.record_label.setText(f"录制中：{self.record_path} · {self.recorded}帧")
            self.log.write(json.dumps({"record_frame":self.recorded,"host_monotonic":time.monotonic(),
                "telemetry":self.last_info},ensure_ascii=False)+"\n");self.log.flush()
        except (OSError,ValueError,cv2.error) as exc:self.stop_recording();self.status.setText("录制停止："+str(exc))

    def stop_recording(self):
        if self.writer is not None:
            self.writer.release();self.writer=None
            self.record_label.setText(f"录制结束：{self.record_path} · {self.recorded}帧")
        if self.log is not None:self.log.close();self.log=None
        self.record_button.setText("录制实时画面")

    def stop(self):
        self.timer.stop();owned=self._owns_connection;self._owns_connection=False;self.ready=False
        if self.socket.state()==QAbstractSocket.ConnectedState:
            self.socket.write(b"BYPASS_CLOSE\n");self.socket.flush()
        self.socket.abort();self.stream.stop();self.stop_recording()
        self.buffer.clear();self.pending=self.poll_pending=self.drive_pending=False;self.applied=self.last_info=self.drive=None
        self.sequence=0;self.last_frame=-1;self.frame_at=self.image_at=0.;self.overlay=None
        self.plan_canvas.set_frame(None);self.plan_label.setText("四点：已停止")
        self.canvas.set_frame(None);self.stage_label.setText("板端阶段：—");self.result_label.setText("调试已停止")
        self.drive_label.setText("已断开；重新连接不会自动巡航");self.controls()
        if owned:self.connection_active.emit(False)

    def disconnected(self):
        if self._owns_connection:self.stop();self.status.setText("板端连接已断开，巡航停止")

    def error(self,*_):
        message=self.socket.errorString();self.stop();self.status.setText("绕障连接失败："+message)

    def hideEvent(self,event):
        self.stop();super().hideEvent(event)
