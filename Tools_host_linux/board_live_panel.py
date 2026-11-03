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
from PySide6.QtCore import Qt,QTimer,Signal,QSaveFile,QIODevice
from PySide6.QtGui import QKeySequence,QShortcut
from PySide6.QtNetwork import QAbstractSocket,QTcpSocket
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QLineEdit,
    QPushButton,QSpinBox,QDoubleSpinBox,QComboBox,QCheckBox,QFileDialog,QScrollArea,QTabWidget)
from mjpeg_stream import MjpegStream
from board_debug_core import PARAMETERS,STAGES,REASONS

DATA=Path("/home/hl/05_AI/01_codex/03_Data/目标板绕行_20261101/实时巡航_20261102")
PARAMETER_FILE=DATA/"bypass-template.json"
SCALED=("route_speed_mmps","route_accel_mmps2","route_decel_mmps2")
LIVE_PARAMETERS=PARAMETERS+(("vehicle_width_mm","车身最宽处含轮胎（毫米；0未标定）",0,600,0),
                            ("margin_mm","每侧额外余量（毫米；需实测）",0,150,0),
                            ("angle_deg","四点绕出 / 回归角度（度）",5,75,45),
                            ("out_cm","P0→P1 实际段长（厘米）",5,150,20),
                            ("pass_cm","P1→P2 实际段长（厘米）",5,200,30),
                            ("return_cm","P2→P3 实际段长（厘米）",5,150,20),
                            ("route_speed_mmps","四点绕行最高速度（米/秒）",50,7000,160),
                            ("route_accel_mmps2","起步加速度（米/秒²）",50,5000,400),
                            ("route_decel_mmps2","减速度（米/秒²）",50,5000,600))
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
    "CLICK_ROUTE_REQUIRED":"请冻结逆透视图并点选、应用四点",
    "CLICK_ROUTE_READY":"点选路径就绪，执行中允许穿黑",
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
    ) or any(type(values[k]) is not int or values[k] not in (0,1) for k in ("right",)) or type(values["plan_mode"]) is not int or values["plan_mode"] not in (0,1,2) or values["near_y"]>=values["side_y"]:
        raise ValueError("板端绕障参数无效")
    return values

def checked_template(data):
    if not isinstance(data,dict) or set(data)!={"version","values","offsets_mm","source"} or type(data["version"]) is not int or data["version"]!=1:
        raise ValueError("四点模板版本或格式不正确")
    values=checked_values(data["values"]);points=data["offsets_mm"]
    if values["plan_mode"]!=2 or data["source"] not in ("board","screenshot-rounded-1mm"):
        raise ValueError("模板必须来自四点点选模式")
    if not isinstance(points,list) or len(points)!=4 or any(not isinstance(p,list) or len(p)!=2 or any(
        type(v) not in (int,float) or not math.isfinite(v) for v in p) for p in points):raise ValueError("模板四点无效")
    if points[0]!=[0,0] or any(abs(x)>3000 or y<0 or y>4000 for x,y in points):raise ValueError("模板必须以P0为相对原点")
    for a,b in zip(points,points[1:]):
        if b[1]<=a[1]+10 or not 20<=math.hypot(b[0]-a[0],b[1]-a[1])<=2000:raise ValueError("模板点序或段长无效")
    side=1 if values["right"] else -1
    if any(points[i][0]*side<20 for i in (1,2)):raise ValueError("模板方向与左右绕行选择不符")
    return data

def read_template():
    if PARAMETER_FILE.stat().st_size>20000:raise ValueError("模板文件过大")
    return checked_template(json.loads(PARAMETER_FILE.read_text()))

class BoardLivePanel(QWidget):
    connection_active=Signal(bool)
    def __init__(self,canvas_class,parent=None,debug_port=8091,image_port=8081):
        super().__init__(parent)
        self.template=None
        self.template_requires_freeze=False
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
        self.snapshot=None;self.click_points=[];self.frozen_image=None;self.operation_error=""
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
        self.click_canvas=canvas_class("停车冻结逆透视图，再依次点选P0、P1、P2、P3")
        self.click_canvas.clicked.connect(self.click_point)
        self.click_canvas.setToolTip("冻结前显示实时参考画面；冻结成功后显示逆透视图，才可点选P0～P3")
        self.views.addTab(self.canvas,"实时画面");self.views.addTab(self.plan_canvas,"四点示意（非实车定位）");self.views.addTab(self.click_canvas,"逆透视点选")
        left.addWidget(self.views,1)
        self.plan_label=QLabel("四点：尚未生成");self.plan_label.setWordWrap(True);left.addWidget(self.plan_label)
        self.result_label=QLabel("路线：—");self.result_label.setWordWrap(True);left.addWidget(self.result_label)
        body.addLayout(left,2);form=QFormLayout();self.spins={}
        self.plan_mode=QComboBox();self.plan_mode.addItems(["原边界偏移巡航","四点路径预览（暂不驱动车辆）","逆透视点选并执行"])
        form.addRow("调试步骤",self.plan_mode);self.plan_mode.currentIndexChanged.connect(self.dirty)
        self.direction=QComboBox();self.direction.addItems(["左绕","右绕（真实录像待验证）"]);form.addRow("人工指定方向",self.direction)
        self.direction.currentIndexChanged.connect(self.dirty)
        for k,title,lo,hi,value in LIVE_PARAMETERS:
            spin=QDoubleSpinBox() if k in SCALED else QSpinBox()
            if k in SCALED:spin.setDecimals(3);spin.setSingleStep(.02 if k==SCALED[0] else .1)
            scale=1000 if k in SCALED else 1
            spin.setRange(lo/scale,hi/scale) if k in SCALED else spin.setRange(lo,hi)
            spin.setValue(value/scale if k in SCALED else value);spin.valueChanged.connect(self.dirty)
            self.spins[k]=spin
            if k in SCALED:form.insertRow(2+SCALED.index(k),title,spin)
            else:form.addRow(title,spin)
        self.capture_button=QPushButton("停车冻结逆透视图，重新点选")
        self.capture_button.clicked.connect(self.capture)
        self.points_button=QPushButton("应用P0～P3（不自动启动）")
        self.points_button.clicked.connect(self.apply_points)
        self.click_label=QLabel("P0仍是车轴前27厘米的近端参考点；四点均按实时裁切下沿到达切换，连续跟随。")
        self.click_label.setWordWrap(True)
        form.addRow(self.capture_button);form.addRow(self.points_button);form.addRow(self.click_label)
        self.apply_button=QPushButton("应用到板端并重置状态");self.apply_button.clicked.connect(self.apply)
        self.save_button=QPushButton("保存参数与四点模板");self.save_button.clicked.connect(self.save)
        self.load_button=QPushButton("读取参数与四点模板");self.load_button.clicked.connect(self.load)
        self.use_template=QCheckBox("按模板展开四点（冻结后点P0定位）")
        self.use_template.toggled.connect(lambda _:self.controls())
        form.insertRow(5,self.use_template)
        hint=QLabel("巡航沿用正常行驶当前已应用的PID和限幅；不自动切换档位，参数变更先停车。\n"
                    "四点速度不超过当前巡航基础上限；保存到电脑，读取后须应用、重新冻结并点P0定位。\n"
                    "点选执行以四点坐标为准，45度和段长参数只用于几何预览。\n"
                    "关闭、切换录像页、最小化、断连、视觉失效均停止；重新连接需手动启动。\n"
                    "录制保存带标注画面及旁边的遥测日志，两路到达时间并非严格逐帧同步。")
        hint.setWordWrap(True);form.addRow(hint)
        parameters=QWidget();parameters.setLayout(form);scroll=QScrollArea();scroll.setWidgetResizable(True)
        scroll.setWidget(parameters);right=QVBoxLayout();right.addWidget(scroll,1)
        for button in (self.apply_button,self.save_button,self.load_button):right.addWidget(button)
        body.addLayout(right,1);layout.addLayout(body,1)
        for key in ("Space","Escape"):
            shortcut=QShortcut(QKeySequence(key),self);shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.stop_cruise)
        self.controls()

    def values(self):
        return {**{k:round(s.value()*1000) if k in SCALED else s.value() for k,s in self.spins.items()},"right":self.direction.currentIndex(),
            "plan_mode":self.plan_mode.currentIndex()}

    def set_values(self,values):
        for k,spin in self.spins.items():spin.setValue(values[k]/1000 if k in SCALED else values[k])
        self.direction.setCurrentIndex(values["right"]);self.plan_mode.setCurrentIndex(values["plan_mode"])

    def notice(self,message):
        self.operation_error=message;self.status.setText(message)

    def save(self):
        if not self.save_button.isEnabled():return
        try:
            if PARAMETER_FILE.exists():read_template() # 坏文件或未知版本不静默覆盖。
            points=self.last_info["click_route"]["points_mm"];origin=points[0]
            data=checked_template({"version":1,"values":self.applied,"source":"board",
                "offsets_mm":[[p[0]-origin[0],p[1]-origin[1]] for p in points]})
            PARAMETER_FILE.parent.mkdir(parents=True,exist_ok=True)
            encoded=json.dumps(data,ensure_ascii=False,indent=2).encode();file=QSaveFile(str(PARAMETER_FILE))
            if not file.open(QIODevice.WriteOnly) or file.write(encoded)!=len(encoded) or not file.commit():raise OSError(file.errorString())
            self.template=data;self.use_template.setChecked(True)
            self.notice("板端回读参数和四点相对模板已保存到电脑："+str(PARAMETER_FILE))
        except (OSError,ValueError,KeyError,TypeError) as exc:self.notice("保存失败："+str(exc))
        self.controls()

    def load(self):
        if not self.load_button.isEnabled():return
        try:
            data=read_template();self.set_values(data["values"]);self.template=data;self.use_template.setChecked(True)
            self.template_requires_freeze=True;self.snapshot=None;self.click_points=[];self.frozen_image=None
            note="（截图按1毫米显示精度保存）" if data["source"]=="screenshot-rounded-1mm" else ""
            self.notice("已读取到编辑区"+note+"；请应用参数、重新冻结后点P0展开模板，核对并应用四点；不会自动启动。")
        except (OSError,ValueError,KeyError,TypeError) as exc:self.notice("读取失败："+str(exc))
        self.controls()

    def controls(self):
        now=time.monotonic();current=bool(self.ready and self.last_info and self.applied==self.values()
            and self.last_info["valid"] and now-self.frame_at<.5 and now-self.image_at<.5)
        drive=self.drive or {};running=drive.get("running",False)
        self.start_button.setEnabled(bool(current and drive.get("supported") and drive.get("powered")
            and not running and not (self.plan_mode.currentIndex()==2 and self.template_requires_freeze) and not self.drive_pending and not self.pending and (self.plan_mode.currentIndex()==0 or
                self.plan_mode.currentIndex()==2 and drive.get("route_ready") is True)))
        clickable=self.ready and self.applied==self.values() and self.plan_mode.currentIndex()==2 and not running and not self.pending and not self.drive_pending
        self.capture_button.setEnabled(bool(clickable))
        self.points_button.setEnabled(bool(clickable and self.snapshot and len(self.click_points)==4))
        self.stop_button.setEnabled(self.ready)
        self.record_button.setEnabled(self.writer is not None or self.ready and self.overlay is not None and now-self.image_at<.5)
        self.apply_button.setEnabled(self.ready and not running and not self.drive_pending and not self.pending)
        editable=self.ready and not running and not self.drive_pending and not self.pending
        self.load_button.setEnabled(bool(editable))
        self.save_button.setEnabled(bool(editable and not self.template_requires_freeze and self.last_info and self.applied==self.values() and
            self.last_info.get("click_route",{}).get("valid") and self.plan_mode.currentIndex()==2))
        self.use_template.setEnabled(bool(editable and self.template and not self.click_points))
        for w in (*self.spins.values(),self.direction,self.plan_mode):w.setEnabled(not running and not self.drive_pending)
        for k in ("angle_deg","out_cm","pass_cm","return_cm"):
            self.spins[k].setEnabled(not running and not self.drive_pending and self.plan_mode.currentIndex()==1)
        for k in SCALED:self.spins[k].setEnabled(not running and not self.drive_pending and self.plan_mode.currentIndex()==2)
        if not self.ready:reason="请先连接实时绕障画面"
        elif self.pending or self.drive_pending:reason="等待板端确认操作"
        elif running:reason="绕障巡航运行中"
        elif not self.last_info:reason="等待当前参数对应的板端新帧"
        elif self.applied!=self.values():reason="参数已修改，请应用到板端并重置状态"
        elif self.plan_mode.currentIndex()==2 and self.template_requires_freeze:reason="模板已读取，请重新冻结并点P0定位，核对并应用四点"
        elif self.plan_mode.currentIndex()==1:reason="四点规划预览：只显示路径，尚未接入P1/P2/P3到点控制"
        elif self.plan_mode.currentIndex()==2 and not drive.get("route_ready"):
            reason="本轮路径已使用，须停车重新冻结点选" if drive.get("route_used") else "请停车冻结逆透视图，点选并应用P0～P3；冻结后不要移动车辆"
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
        else:self.pending=True;self.operation_error=""
        self.sent_at=time.monotonic()

    def apply(self):
        if not self.apply_button.isEnabled():return
        try:v=checked_values(self.values())
        except ValueError as exc:self.status.setText(str(exc));return
        self.stop_recording();self.last_info=None;self.applied=None
        self.plan_canvas.set_frame(None);self.plan_label.setText("等待新参数对应的四点路径")
        self.snapshot=None;self.click_points=[];self.frozen_image=None;self.click_canvas.set_frame(None)
        self.send("BYPASS_SET 5 "+" ".join(str(v[k]) for k in KEYS));self.controls()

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

    def capture(self):
        if not self.capture_button.isEnabled():return
        self.stop_recording();self.snapshot=None;self.click_points=[];self.frozen_image=None
        self.click_canvas.set_frame(self.overlay);self.last_info=None
        self.plan_label.setText("正在获取冻结的逆透视图；此时显示的实时参考画面不可点选")
        self.send("BYPASS_CAPTURE");self.controls()

    def click_point(self,x,y):
        if not self.snapshot or self.frozen_image is None or len(self.click_points)>=4 or (self.drive or {}).get("running") or self.pending:return
        if not self.click_points and self.use_template.isChecked() and self.template:
            scale=self.snapshot.get("mm_per_pixel")
            if type(scale) not in (int,float) or not math.isfinite(scale) or not .1<=scale<=100:
                self.notice("冻结图缺少有效毫米比例，请更新板端程序并重新冻结");return
            if self.direction.currentIndex()!=self.template["values"]["right"]:
                self.notice("模板左右方向不符，请恢复方向或取消按模板展开");return
            points=[(round(x+p[0]/scale),round(y-p[1]/scale)) for p in self.template["offsets_mm"]]
            if any(not 0<=a<=399 or not 0<=b<=399 for a,b in points):
                self.notice("模板超出当前逆透视范围，请重新定位P0或取消模板后手动选点");return
            self.click_points=points
        else:self.click_points.append((x,y))
        image=self.frozen_image.copy()
        for i,p in enumerate(self.click_points):
            if i:cv2.line(image,self.click_points[i-1],p,(200,0,200),2)
            cv2.circle(image,p,4,(0,0,255),-1);cv2.putText(image,f"P{i}",(p[0]+5,p[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
        self.click_canvas.set_frame(image)
        self.click_label.setText("已选4点，请应用路径后查看板端换算坐标，再手动启动。" if len(self.click_points)==4 else f"已选{len(self.click_points)}点，下一点P{len(self.click_points)}")
        self.controls()

    def apply_points(self):
        if not self.points_button.isEnabled():return
        self.last_info=None
        self.send("BYPASS_POINTS 5 "+str(self.snapshot["id"])+" "+" ".join(str(v) for p in self.click_points for v in p))
        self.controls()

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
        if len(self.buffer)>262144:self.stop();self.status.setText("板端数据过长，已断开");return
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
        if any(type(data[k]) not in (int,float) or not math.isfinite(data[k]) or not 0<=data[k]<=7 for k in ("route_speed_mps","route_target_mps")):
            raise ValueError("独立绕行速度回读无效")
        if not isinstance(data["reason"],str) or any(type(data[k]) is not int for k in ("left_pwm","right_pwm")):
            raise ValueError("巡航输出字段无效")
        self.drive=data
        state="运行中" if data["running"] else {
            "stopped":"已停车","vision":"路线失效，已停车","disarmed":"已停车",
            "control_not_ready":"等待控制采样","drive_disabled":"当前板端仅联调，动力关闭",
            "gear_uncalibrated":"旧板端仍要求二档，请更新本轮main",
            "vision_source":"等待本窗口的新视觉帧","unsupported":"当前板端没有绕障巡航接口",
            "busy":"请先停止其他电机控制模式","ring_timeout":"调试心跳超时，已停车",
        }.get(data["reason"],data["reason"])
        self.drive_label.setText(f"板端：{state} · 当前巡航基础 {data['speed_mps']:.3f}米/秒 · PWM {data['left_pwm']}/{data['right_pwm']}")
        if all(type(data.get(k)) in (int,float) and math.isfinite(data[k]) for k in ("left_mps","right_mps")):
            self.drive_label.setText(self.drive_label.text()+f" · 实测轮速 L/R {data['left_mps']:+.4f}/{data['right_mps']:+.4f}米/秒")
        if self.plan_mode.currentIndex()==2:
            self.drive_label.setText(self.drive_label.text()+f" · 绕行上限 {data['route_speed_mps']:.3f}米/秒 · 本拍目标 {data['route_target_mps']:.3f}米/秒")
        if data.get("yaw_valid") is True and type(data.get("yaw_dps")) in (int,float) and math.isfinite(data["yaw_dps"]):
            self.drive_label.setText(self.drive_label.text()+f" · Z角速度 {data['yaw_dps']:+.1f}°/秒")

    def line(self,line):
        if line=="BOARDVISION 5":return
        if line.startswith("BYPASS 5 ") or line.startswith("BYPASS_CAPTURE 5 ") or line=="BYPASS_WAIT 5":self.poll_pending=False
        else:self.pending=False
        if line.startswith("ERR ") and self.ready and not (self.drive or {}).get("running"):
            self.pending=self.poll_pending=self.drive_pending=False
            reasons={"capture_needs_fresh_stopped_target_at_row":"请保持车辆静止，并让稳定底座到达指定行",
                "capture_mode_changed":"调试模式已改变，请应用点选模式并重新冻结",
                "capture_id_mismatch":"冻结图已被重置或不属于当前会话，请重新冻结",
                "capture_not_stopped":"当前电机控制模式尚未停止，请先停止巡航或遥控",
                "capture_control_stale":"控制采样超过20毫秒，请等采样恢复后重试应用",
                "capture_imu_stale":"陀螺仪数据失效或过期，请等数据恢复后重试应用",
                "capture_wheel_moved":"冻结后编码器检测到轮动，请重新冻结",
                "capture_yaw_moved":"冻结后检测到持续转动或累计转角，请重新冻结",
                "capture_moved":"冻结后检测到轮动或累计转角，请重新冻结",
                "capture_moved_or_expired":"车辆已移动或冻结图已失效，请重新冻结",
                "click_outside_camera":"选点超出相机可用区域，请重新选择",
                "endpoint_must_be_white":"P0和P3必须位于白色赛道内",
                "click_order":"请按由近到远顺序选择P0、P1、P2、P3",
                "arrival_line_invalid":"裁切下沿标定无效，请检查地面逆透视标定",
                "click_direction":"P1、P2的偏移方向与左右绕行选择不符",
                "end_tangent_missing":"P3附近缺少完整道路，请选择边界清晰的回归点",
                "route_geometry":"点间距离不符合当前模块范围，请重新选择",
                "capture_stopped_mode2_required":"请先停车，并应用逆透视点选模式"}
            self.operation_error="板端拒绝："+reasons.get(line[4:],line[4:])+"；修正后重试"
            self.status.setText(self.operation_error)
            self.controls();return
        if line.startswith("ERR "):
            self.stop();self.status.setText("板端拒绝请求："+line+"；请核对已应用参数及板端版本");return
        if line.startswith("BYPASS_CAPTURE 5 "):
            data=json.loads(line[17:])
            if type(data["id"]) is not int or data["id"]<1 or data["width"]!=400 or data["height"]!=400 or data["p0_forward_mm"]!=270:
                raise ValueError("冻结图参数无效")
            encoded=bytes.fromhex(data["bits_hex"])
            if len(encoded)!=20000:raise ValueError("冻结逆透视图无效")
            image=cv2.cvtColor(np.unpackbits(np.frombuffer(encoded,np.uint8)).reshape(400,400)*255,cv2.COLOR_GRAY2BGR)
            self.snapshot=data;self.click_points=[];self.frozen_image=image;self.operation_error="";self.template_requires_freeze=False
            self.click_canvas.set_frame(image);self.views.setCurrentWidget(self.click_canvas)
            self.plan_label.setText("逆透视图已冻结，现在可依次点选P0、P1、P2、P3；冻结后不要移动车辆")
            self.click_label.setText("已冻结，请只点P0定位，按毫米比例展开模板四点，核对后再应用。" if self.use_template.isChecked() and self.template else
                "已冻结，依次点选P0→P1→P2→P3。P0为车轴前27厘米的中心线点；P3回白色赛道。到点按裁切下沿，不再等车轴开到P点。")
        elif line.startswith("BYPASS_CONFIG 5 "):
            data=json.loads(line[16:]);v=checked_values(data["values"])
            if type(data["revision"]) is not int or data["revision"]<1:raise ValueError("版本无效")
            opening=not self.ready
            self.operation_error=""
            self.revision=data["revision"];self.applied=None;self.last_info=None
            self.sequence=0 if opening else self.stream.latest(self.sequence)[0]
            self.image_at=self.frame_at=0.;self.overlay=None;self.canvas.set_frame(None)
            self.plan_canvas.set_frame(None);self.plan_label.setText("冻结前显示实时参考画面，暂不可点选；请停车后点击右侧冻结按钮" if v["plan_mode"]==2 and self.snapshot is None else "等待本帧四点路径")
            self.set_values(v);self.ready=True;self.drive_state(data["drive"])
            if opening:self.views.setCurrentWidget(self.canvas);self.stream.start(f"http://{self.host}:{self.image_port}/stream")
            self.status.setText("模式已确认，等待板端实际应用的新帧")
        elif line.startswith("BYPASS_DRIVE 5 "):
            self.drive_pending=False;self.drive_state(json.loads(line[15:]))
        elif line=="BYPASS_WAIT 5":self.status.setText("等待板端绕障帧")
        elif line.startswith("BYPASS 5 "):
            data=json.loads(line[9:]);v=checked_values(data["values"])
            if data["source"]!="board" or data["revision"]!=self.revision or type(data["stage"]) is not int or not 0<=data["stage"]<7:
                raise ValueError("结果来源、阶段或版本不匹配")
            if type(data["frame"]) is not int or data["frame"]<1 or type(data["valid"]) is not bool:
                raise ValueError("帧号或有效性错误")
            if type(data["deviation"]) not in (int,float) or not math.isfinite(data["deviation"]) or abs(data["deviation"])>160:
                raise ValueError("路径偏差无效")
            if data["frame"]<self.last_frame:raise ValueError("板端帧号倒退")
            if data["frame"]!=self.last_frame:self.frame_at=time.monotonic();self.last_frame=data["frame"]
            if v["plan_mode"]!=2:self.show_plan(data["plan"])
            else:
                route=data.get("click_route",{})
                if route.get("valid"):
                    pts=route["points_mm"]
                    if len(pts)!=4 or any(len(p)!=2 or any(not math.isfinite(x) for x in p) for p in pts):raise ValueError("点选路径无效")
                    self.plan_label.setText("P点地面坐标（厘米，下沿参考）："+" / ".join(f"P{i}({p[0]/10:+.1f},{p[1]/10:.1f})" for i,p in enumerate(pts))+
                        f"；裁切下沿到点 · P3回正角 {route['final_heading_deg']:+.1f}°")
            self.last_info=data;self.applied=v;self.drive_state(data["drive"])
            if not data["valid"] and self.drive["running"] and not self.drive_pending:self.stop_cruise()
            if v["plan_mode"]==2:
                route=self.drive.get("route",{});names=["待启动","初始对准","连续跟随裁切下沿","P3道路回正","完成并停车","故障停车"]
                stage=route.get("stage",0)
                if type(stage) is not int or not 0<=stage<len(names):raise ValueError("到点阶段无效")
                prefix="停车 · 上轮阶段：" if stage and not self.drive["running"] else "执行阶段："
                self.stage_label.setText(f"{prefix}{names[stage]} · P{route.get('target',0)} · 距下沿{route.get('distance_mm',0)/10:.1f}厘米 · 航向{route.get('heading_deg',0):+.1f}°")
                if all(type(route.get(k)) in (int,float) and math.isfinite(route[k]) for k in ("lookahead_mm","cross_track_mm","target_yaw_dps")):
                    why={"follow_crop_reference":"连续跟随","corner_brake":"转弯前减速","end_brake":"末端减速",
                         "turn_limit":"保留转向余量","yaw_tracking":"等待转向跟上","path_error":"偏差限速",
                         "route_off_path":"偏离路径，停车","route_turn_not_following":"转向持续未跟上，停车",
                         "final_align":"P3回正","done":"完成"}.get(route.get("reason"),route.get("reason",""))
                    self.stage_label.setText(self.stage_label.text()+f"\n{why} · 前瞻{route['lookahead_mm']/10:.1f}厘米 · 路径偏差{route['cross_track_mm']/10:.1f}厘米 · 目标角速度{route['target_yaw_dps']:+.1f}°/秒")
                    if type(route.get("yaw_limit_dps")) in (int,float) and math.isfinite(route["yaw_limit_dps"]) and route["yaw_limit_dps"]>0:
                        self.stage_label.setText(self.stage_label.text()+f" · 本轮角速度上限±{route['yaw_limit_dps']:.1f}°/秒")
            else:self.stage_label.setText(("视觉观察阶段（不代表到点）：" if v["plan_mode"] else "板端阶段：")+STAGES[data["stage"]])
            self.result_label.setText(f"锁定目标 {data['target_id']} · 路线 {'有效' if data['valid'] else '无效'} · 偏差 {data['deviation']:+.1f}像素\n"
                f"{REASONS.get(data['reason'],data['reason'])} · {ROUTE_REASONS.get(data['route_reason'],data['route_reason'])}")
            status=f"板端帧 {data['frame']} · 参数版本 {self.revision} · 主窗口取流已暂停"
            self.status.setText(status+(" · "+self.operation_error if self.operation_error else ""))
        elif line!="BYPASS_CLOSED 5":raise ValueError("板端程序版本不匹配，请更新本轮main并重启上位机")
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
                if self.plan_mode.currentIndex()==2 and self.snapshot is None:self.click_canvas.set_frame(image)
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
        self.snapshot=None;self.click_points=[];self.frozen_image=None;self.operation_error="";self.click_canvas.set_frame(None)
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
