"""Actual localhost TCP + MJPEG, GUI ownership, cruise lifecycle and decoded AVI checks."""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import sys,json,time,socketserver,threading,tempfile,unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt,QPoint
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import FrameCanvas,VisionHost
from board_live_panel import BoardLivePanel,LIVE_PARAMETERS,DATA,checked_template

class DebugHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"BOARDVISION 5\n")
        for raw in self.rfile:
            cmd=raw.decode().strip();s=self.server;s.commands.append(cmd)
            if cmd=="BYPASS_OPEN":
                s.running=False
                result="ERR syntax" if s.old else self.config()
            elif cmd=="BYPASS_CLOSE":
                s.running=False;result="BYPASS_CLOSED 5"
            elif cmd.startswith("BYPASS_CRUISE "):
                s.running=cmd.endswith(" 1");s.route_used=s.route_used or s.running and s.values["plan_mode"]==2;result="BYPASS_DRIVE 5 "+json.dumps(self.drive())
            elif cmd.startswith("BYPASS_SET 5 "):
                values=list(map(int,cmd[13:].split()));s.values=dict(zip(s.values,values));s.revision+=1;result=self.config()
            elif cmd=="BYPASS_CAPTURE":
                s.capture_pending=True;s.route_ready=False;s.route_used=False;s.revision+=1;result=self.config()
            elif cmd.startswith("BYPASS_POINTS 5 "):
                s.selected=cmd.split()[3:];s.route_ready=True;s.revision+=1;result=self.config()
            elif cmd=="BYPASS_GET" and s.capture_pending:
                s.capture_pending=False
                result="BYPASS_CAPTURE 5 "+json.dumps(dict(id=99,motion_epoch=0,width=400,height=400,p0_forward_mm=270,mm_per_pixel=2.,
                    bits_hex=np.packbits(np.ones((400,400),np.uint8)).tobytes().hex()))
            elif cmd=="BYPASS_GET":
                if not s.freeze:s.frame+=1
                result="BYPASS 5 "+json.dumps(dict(source="board",frame=s.frame,timestamp_ms=123456,
                    stage=1,phase="APPROACH",reason="BASE_CONFIRMED",route_reason=s.route_reason,
                    target_id=1,observed=True,confirmed=True,valid=s.valid,deviation=-12.,target_y=55,
                    center_points=32,revision=s.revision+(1 if s.bad_revision else 0),
                    values=s.values,drive=self.drive(),plan=self.plan(),click_route=dict(valid=s.route_ready,points_mm=[[0,270],[-140,410],[-140,710],[0,850]],final_heading_deg=0)))
            else:result="ERR syntax"
            try:self.wfile.write((result+"\n").encode());self.wfile.flush()
            except OSError:break
        self.server.running=False
    def drive(self):
        s=self.server
        return dict(supported=True,running=s.running,powered=s.powered,speed_mps=.3,reason="running" if s.running else "stopped",
                    route_speed_mps=s.values["route_speed_mmps"]/1000,route_target_mps=.12 if s.running else 0.,
                    route_ready=s.route_ready and not s.route_used,route_used=s.route_used,route=dict(stage=2 if s.running else 0,target=1,distance_mm=200,heading_deg=-45,
                        lookahead_mm=80,cross_track_mm=12,target_yaw_dps=-25,yaw_limit_dps=180,reason="corner_brake"),left_pwm=100 if s.running else 0,right_pwm=90 if s.running else 0,yaw_valid=True,yaw_dps=5.)
    def plan(self):
        v=self.server.values
        generated=bool(v["plan_mode"] and self.server.valid)
        return dict(generated=generated,projected=False,current_frame_only=True,reason="PLAN_LOCAL_TANGENT_ONLY",
                    origin="visible_near_road",points_mm=[[0,0],[-141.421,141.421],[-141.421,441.421],[0,582.843]] if generated else [],
                    image_points=[None]*4 if generated else [])
    def config(self):
        s=self.server
        return "BYPASS_CONFIG 5 "+json.dumps(dict(revision=s.revision,values=s.values,drive=self.drive(),plan=self.plan(),click_route=dict(valid=s.route_ready,points_mm=[[0,270],[-140,410],[-140,710],[0,850]],final_heading_deg=0)))

class ImageHandler(BaseHTTPRequestHandler):
    def log_message(self,*_):pass
    def do_GET(self):
        self.server.requests+=1
        self.send_response(200);self.send_header("Content-Type","multipart/x-mixed-replace; boundary=frame");self.end_headers()
        try:
            while not self.server.stopping:
                data=self.server.jpeg
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "+str(len(data)).encode()+b"\r\n\r\n"+data+b"\r\n")
                self.wfile.flush();time.sleep(.04)
        except (OSError,ConnectionError):pass

class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        self.debug=socketserver.ThreadingTCPServer(("127.0.0.1",0),DebugHandler);self.debug.daemon_threads=True
        self.debug.commands=[];self.debug.old=False;self.debug.running=False;self.debug.powered=True
        self.debug.capture_pending=False;self.debug.route_ready=False;self.debug.route_used=False;self.debug.selected=[]
        self.debug.freeze=False;self.debug.valid=True;self.debug.route_reason="BYPASS_LEFT"
        self.debug.bad_revision=False;self.debug.frame=1;self.debug.revision=1
        self.debug.values={k:v for k,_,_,_,v in LIVE_PARAMETERS};self.debug.values["right"]=0;self.debug.values["plan_mode"]=0
        self.debug.values["vehicle_width_mm"]=160  # 模拟服务的有效路线条件，不代表实车尺寸。
        self.http=ThreadingHTTPServer(("127.0.0.1",0),ImageHandler);self.http.daemon_threads=True
        self.http.stopping=False;self.http.requests=0
        image=np.zeros((120,160,3),np.uint8);image[25:93,25:135]=255
        image[45:50,65:85]=(0,255,0);ok,jpeg=cv2.imencode(".jpg",image);assert ok
        self.http.jpeg=jpeg.tobytes()
        for server in (self.debug,self.http):threading.Thread(target=server.serve_forever,daemon=True).start()
        self.panel=BoardLivePanel(FrameCanvas,debug_port=self.debug.server_address[1],image_port=self.http.server_address[1])
        self.panel.show();self.panel.host_edit.setText("127.0.0.1")
    def tearDown(self):
        self.panel.stop();self.panel.close();self.http.stopping=True
        self.debug.shutdown();self.debug.server_close();self.http.shutdown();self.http.server_close()
    def wait(self,predicate,message="条件未就绪",timeout=2500):
        start=time.monotonic()
        while time.monotonic()-start<timeout/1000:
            if predicate():return
            QTest.qWait(20)
        self.fail(message+"; "+self.panel.status.text())
    def connect(self):
        self.panel.connect_source();self.wait(lambda:self.panel.start_button.isEnabled(),"未收到可启动的真实实时画面")
    def start(self):
        self.connect();self.assertFalse(self.debug.running)
        self.panel.start_cruise();self.wait(lambda:self.debug.running and not self.panel.drive_pending)

    def test_live_uses_one_image_connection_no_automatic_cruise(self):
        self.connect();self.assertIsNotNone(self.panel.canvas._image)
        self.assertEqual(self.http.requests,1);self.assertFalse(self.debug.running)
        self.assertNotIn("BYPASS_CRUISE 1",self.debug.commands)
        self.panel.stop();self.wait(lambda:not self.debug.running)

    def test_start_stop_invalid_frame_and_no_automatic_resume(self):
        self.start();self.debug.valid=False
        self.wait(lambda:self.panel.last_info and not self.panel.last_info["valid"])
        self.assertFalse(self.panel.start_button.isEnabled())
        # Board normally stops on its own invalid result; UI sends explicit stop on stale telemetry too.
        self.debug.freeze=True
        self.wait(lambda:not self.debug.running,timeout=1800)
        self.debug.valid=True;self.debug.freeze=False
        self.wait(lambda:not self.panel.drive_pending and self.panel.start_button.isEnabled())
        self.assertFalse(self.debug.running)

    def test_recording_decodes_and_stops_on_disconnect(self):
        self.connect();DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as folder:
            path=Path(folder)/"real-stream.avi";self.panel.start_recording(path)
            self.wait(lambda:self.panel.recorded>=4);count=self.panel.recorded
            self.panel.stop();self.assertIsNone(self.panel.writer);self.assertIsNone(self.panel.log)
            cap=cv2.VideoCapture(str(path));frames=[]
            while True:
                ok,image=cap.read()
                if not ok:break
                frames.append(image)
            cap.release();self.assertGreaterEqual(len(frames),count);self.assertEqual(frames[0].shape,(120,160,3))
            lines=path.with_suffix(".jsonl").read_text().splitlines();self.assertEqual(len(lines),len(frames))
            self.assertEqual(json.loads(lines[-1])["record_frame"],len(frames))

    def test_parameter_apply_waits_for_new_revision(self):
        self.connect();self.panel.spins["vehicle_width_mm"].setValue(180)
        self.assertFalse(self.panel.start_button.isEnabled())
        self.panel.apply();self.wait(lambda:self.panel.applied and self.panel.applied["vehicle_width_mm"]==180)
        self.assertGreater(self.panel.revision,1)
        self.wait(lambda:self.panel.start_button.isEnabled(),"等待新版参数对应的新图像")

    def test_poll_does_not_disable_apply_or_start_between_replies(self):
        self.connect();self.panel.timer.stop()
        self.wait(lambda:not self.panel.pending)
        for _ in range(3):
            self.panel.poll()  # 请求已发出，但Qt尚未处理板端回复。
            self.assertTrue(self.panel.apply_button.isEnabled(),"只读轮询使重置按钮变灰")
            self.assertTrue(self.panel.start_button.isEnabled(),"只读轮询使启动按钮变灰")
            self.wait(lambda:not self.panel.poll_pending)
        self.panel.spins["vehicle_width_mm"].setValue(180)
        self.panel.poll();QTest.mouseClick(self.panel.apply_button,Qt.LeftButton)
        self.assertTrue(self.panel.pending,"轮询期间的参数点击应立即发送并等待确认")
        self.wait(lambda:self.panel.revision==2)
        self.panel.timer.start()
        self.wait(lambda:self.panel.applied and self.panel.applied["vehicle_width_mm"]==180)
        self.assertEqual(sum(c.startswith("BYPASS_SET 5 ") for c in self.debug.commands),1)

    def test_poll_reply_does_not_acknowledge_a_parameter_write(self):
        self.connect();self.panel.timer.stop()
        self.wait(lambda:not self.panel.pending)
        old_result=dict(self.panel.last_info)
        self.panel.poll();self.panel.spins["vehicle_width_mm"].setValue(180)
        self.panel.apply()
        self.panel.line("BYPASS 5 "+json.dumps(old_result))
        self.assertTrue(self.panel.pending,"旧轮询回复不能解除参数写入等待")
        self.assertFalse(self.panel.apply_button.isEnabled())
        self.assertFalse(self.panel.start_button.isEnabled())

    def test_width_rejection_is_visible_and_apply_remains_clickable(self):
        self.debug.values["vehicle_width_mm"]=0;self.debug.valid=False
        self.debug.route_reason="VEHICLE_WIDTH_REQUIRED";self.panel.connect_source()
        self.wait(lambda:"车宽未标定" in self.panel.start_hint.text() and self.panel.overlay is not None)
        self.panel.timer.stop();self.wait(lambda:not self.panel.pending and not self.panel.poll_pending)
        self.panel.poll();QTest.mouseClick(self.panel.start_button,Qt.LeftButton)
        self.assertNotIn("BYPASS_CRUISE 1",self.debug.commands)
        self.panel.spins["vehicle_width_mm"].setValue(180)
        QTest.mouseClick(self.panel.apply_button,Qt.LeftButton)
        self.wait(lambda:self.panel.revision==2)
        self.assertFalse(self.panel.start_button.isEnabled(),"参数确认不能代替新路线证据")
        self.debug.valid=True;self.debug.route_reason="BYPASS_LEFT";self.panel.timer.start()
        self.wait(lambda:self.panel.start_button.isEnabled())
        self.panel.timer.stop();self.wait(lambda:not self.panel.poll_pending)
        self.panel.poll();QTest.mouseClick(self.panel.start_button,Qt.LeftButton)
        self.wait(lambda:self.debug.running and not self.panel.drive_pending)
        self.assertIn("BYPASS_CRUISE 1",self.debug.commands)

    def test_hide_stops_cruise_and_reconnect_does_not_resume(self):
        self.start();self.panel.hide();self.wait(lambda:not self.debug.running)
        self.assertFalse(self.panel._owns_connection);self.panel.show();self.connect()
        self.assertFalse(self.debug.running)

    def test_space_sends_explicit_stop(self):
        self.start();self.panel.setFocus();QTest.keyClick(self.panel,Qt.Key_Space)
        self.wait(lambda:not self.debug.running)
        self.assertIn("BYPASS_CRUISE 0",self.debug.commands)

    def test_switch_to_offline_stops_live_recording_and_cruise(self):
        from board_debug_dialog import BoardDebugDialog
        dialog=BoardDebugDialog(FrameCanvas);self.addCleanup(dialog.close);dialog.show()
        panel=dialog.live;panel.debug_port=self.debug.server_address[1];panel.image_port=self.http.server_address[1]
        panel.host_edit.setText("127.0.0.1");panel.connect_source()
        self.wait(lambda:panel.start_button.isEnabled());panel.start_cruise()
        self.wait(lambda:self.debug.running)
        with tempfile.TemporaryDirectory(dir=DATA) as folder:
            panel.start_recording(Path(folder)/"switch.avi");self.assertIsNotNone(panel.writer)
            dialog.tabs.setCurrentIndex(1)
            self.wait(lambda:not self.debug.running)
            self.assertIsNone(panel.writer);self.assertFalse(panel._owns_connection)

    def test_old_board_and_wrong_revision_are_refused(self):
        self.debug.old=True;self.panel.connect_source()
        self.wait(lambda:"拒绝" in self.panel.status.text())
        self.assertFalse(self.panel._owns_connection);self.assertEqual(self.http.requests,0)
        self.debug.old=False;self.debug.bad_revision=True;self.panel.connect_source()
        self.wait(lambda:"无效" in self.panel.status.text());self.assertFalse(self.panel._owns_connection)
        self.assertIsNone(self.panel.last_info)

    def test_check_mode_cannot_start_powered_cruise(self):
        self.debug.powered=False;self.panel.connect_source()
        self.wait(lambda:self.panel.last_info is not None and self.panel.overlay is not None)
        self.assertFalse(self.panel.start_button.isEnabled());self.panel.start_cruise()
        self.assertNotIn("BYPASS_CRUISE 1",self.debug.commands)

    def test_four_point_preview_settings_and_no_cruise(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(1)
        self.assertFalse(self.panel.start_button.isEnabled());self.panel.apply()
        self.wait(lambda:self.panel.last_info and self.panel.applied["plan_mode"]==1)
        self.assertEqual([self.panel.spins[k].value() for k in ("angle_deg","out_cm","pass_cm","return_cm")],[45,20,30,20])
        self.assertIsNotNone(self.panel.plan_canvas._image)
        self.assertIn("20.0 / 30.0 / 20.0",self.panel.plan_label.text())
        self.assertIn("尚未接入",self.panel.start_hint.text())
        self.panel.start_cruise();self.assertNotIn("BYPASS_CRUISE 1",self.debug.commands)
        self.assertEqual(self.http.requests,1)
        self.panel.stop();self.assertIsNone(self.panel.plan_canvas._image)

    def test_point_selection_page_has_live_reference_before_freeze(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(2);self.panel.apply()
        self.wait(lambda:self.panel.applied and self.panel.applied["plan_mode"]==2 and self.panel.overlay is not None)
        self.panel.views.setCurrentWidget(self.panel.click_canvas)
        self.assertIsNotNone(self.panel.click_canvas._image,"实时画面正常，但点选页冻结前仍为空白")
        self.assertIsNone(self.panel.snapshot)
        self.panel.click_point(80,80);self.assertEqual(self.panel.click_points,[])
        self.assertNotIn("BYPASS_CAPTURE",self.debug.commands)
        self.assertEqual(self.http.requests,1)

    def test_measured_wheel_speed_readout_has_units_and_precision(self):
        self.connect()
        self.panel.drive_state({**self.panel.drive,"left_mps":-.04448,"right_mps":.04448})
        self.assertIn("实测轮速 L/R -0.0445/+0.0445米/秒",self.panel.drive_label.text())

    def prepare_points(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(2);self.panel.apply()
        self.wait(lambda:self.panel.applied and self.panel.applied["plan_mode"]==2)
        self.panel.capture();self.wait(lambda:self.panel.snapshot is not None)
        for x,y in [(200,360),(100,260),(100,130),(200,60)]:self.panel.click_point(x,y)
        self.wait(lambda:self.panel.points_button.isEnabled());self.panel.apply_points()
        self.wait(lambda:self.panel.start_button.isEnabled() and self.panel.save_button.isEnabled())

    def test_independent_speed_and_acceleration_apply_then_confirm(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(2)
        self.panel.spins["route_speed_mmps"].setValue(.24)
        self.panel.spins["route_accel_mmps2"].setValue(.5)
        self.panel.spins["route_decel_mmps2"].setValue(.8)
        self.assertFalse(self.panel.start_button.isEnabled());self.panel.apply()
        self.wait(lambda:self.panel.applied and self.panel.applied["route_speed_mmps"]==240)
        self.assertEqual(self.debug.values["route_accel_mmps2"],500)
        self.assertEqual(self.debug.values["route_decel_mmps2"],800)
        self.assertAlmostEqual(self.panel.spins["route_speed_mmps"].value(),.24)
        self.assertIn("绕行上限 0.240米/秒",self.panel.drive_label.text())
        self.assertIn("当前巡航基础",self.panel.drive_label.text())
        self.wait(lambda:"转弯前减速" in self.panel.stage_label.text())
        self.assertIn("转弯前减速",self.panel.stage_label.text())
        self.assertIn("前瞻8.0厘米",self.panel.stage_label.text())
        self.assertIn("本轮角速度上限±180.0°/秒",self.panel.stage_label.text())
        self.assertNotIn("BYPASS_CRUISE 1",self.debug.commands)

    def test_save_load_relative_route_requires_new_freeze_anchor_and_apply(self):
        self.prepare_points()
        with tempfile.TemporaryDirectory(dir=DATA) as folder,patch("board_live_panel.PARAMETER_FILE",Path(folder)/"route.json"):
            self.panel.save();data=json.loads((Path(folder)/"route.json").read_text())
            frame=self.panel.last_frame;self.wait(lambda:self.panel.last_frame>frame)
            self.assertIn("已保存到电脑",self.panel.status.text())
            self.assertEqual(data["offsets_mm"],[[0,0],[-140,140],[-140,440],[0,580]])
            self.assertEqual(set(data),{"version","values","offsets_mm","source"})
            self.panel.load();self.assertTrue(self.panel.use_template.isChecked())
            self.assertFalse(self.panel.start_button.isEnabled());self.assertIsNone(self.panel.snapshot)
            frame=self.panel.last_frame;self.wait(lambda:self.panel.last_frame>frame)
            self.assertFalse(self.panel.start_button.isEnabled(),"普通遥测不能解除重新冻结要求")
            self.panel.apply();self.wait(lambda:self.panel.capture_button.isEnabled())
            self.panel.capture();self.wait(lambda:self.panel.snapshot is not None)
            self.panel.click_point(200,360)
            self.assertEqual(self.panel.click_points,[(200,360),(130,290),(130,140),(200,70)])
            self.assertFalse(self.panel.start_button.isEnabled());self.wait(lambda:self.panel.points_button.isEnabled());self.panel.apply_points()
            self.wait(lambda:self.panel.start_button.isEnabled());self.assertFalse(self.debug.running)
            self.assertEqual(self.http.requests,1)

    def test_unsynced_or_running_values_cannot_be_saved(self):
        self.prepare_points();self.panel.spins["route_speed_mmps"].setValue(.22)
        self.assertFalse(self.panel.save_button.isEnabled())
        self.panel.spins["route_speed_mmps"].setValue(.16);self.panel.start_cruise()
        self.wait(lambda:self.debug.running and not self.panel.drive_pending)
        self.assertFalse(self.panel.save_button.isEnabled());self.assertFalse(self.panel.load_button.isEnabled())
        self.assertFalse(self.panel.spins["route_speed_mmps"].isEnabled())

    def test_invalid_template_is_rejected_without_changing_controls_or_old_file(self):
        self.prepare_points();before=self.panel.values()
        with tempfile.TemporaryDirectory(dir=DATA) as folder,patch("board_live_panel.PARAMETER_FILE",Path(folder)/"route.json"):
            path=Path(folder)/"route.json";path.write_text('{"version":99}')
            self.panel.load();self.assertEqual(self.panel.values(),before);self.assertIn("读取失败",self.panel.status.text())
            self.panel.save();self.assertEqual(path.read_text(),'{"version":99}');self.assertIn("保存失败",self.panel.status.text())
        valid={"version":1,"values":before,"source":"board","offsets_mm":[[0,0],[-140,140],[-140,440],[0,580]]}
        for points in ([[0,0],[True,140],[-140,440],[0,580]],[[0,0],[-140,float("nan")],[-140,440],[0,580]],
                       [[0,270],[-140,140],[-140,440],[0,580]],[[0,0],[140,140],[140,440],[0,580]]):
            with self.assertRaises(ValueError):checked_template({**valid,"offsets_mm":points})

    def test_template_range_failure_keeps_manual_selection_available(self):
        self.prepare_points()
        self.panel.template={"values":self.panel.values(),"offsets_mm":[[0,0],[-140,140],[-140,440],[0,580]]}
        self.panel.use_template.setChecked(True);self.panel.capture();self.wait(lambda:self.panel.snapshot is not None)
        self.panel.snapshot["mm_per_pixel"]=1e-320;self.panel.click_point(200,360)
        self.assertEqual(self.panel.click_points,[]);self.assertIn("缺少有效毫米比例",self.panel.status.text())
        self.panel.snapshot["mm_per_pixel"]=2.
        self.panel.click_point(10,20);self.assertEqual(self.panel.click_points,[])
        self.assertIn("超出当前逆透视范围",self.panel.status.text())
        self.panel.use_template.setChecked(False);self.panel.click_point(10,20)
        self.assertEqual(self.panel.click_points,[(10,20)])

    def test_precise_freeze_rejections_keep_points_and_connection(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(2);self.panel.apply()
        self.wait(lambda:self.panel.applied and self.panel.applied["plan_mode"]==2)
        self.wait(lambda:self.panel.capture_button.isEnabled());self.panel.capture()
        self.wait(lambda:self.panel.snapshot is not None)
        for x,y in [(200,360),(100,260),(100,130),(200,60)]:self.panel.click_point(x,y)
        for code,text in [("capture_control_stale","控制采样超过20毫秒"),("capture_imu_stale","陀螺仪数据失效"),
            ("capture_id_mismatch","不属于当前会话"),("capture_wheel_moved","编码器检测到轮动"),
            ("capture_yaw_moved","持续转动或累计转角")]:
            self.panel.line("ERR "+code)
            self.assertIn(text,self.panel.status.text())
            self.assertEqual(len(self.panel.click_points),4)
            self.assertIsNotNone(self.panel.snapshot);self.assertTrue(self.panel.ready)
        self.assertEqual(self.http.requests,1);self.assertNotIn("BYPASS_CRUISE 1",self.debug.commands)

    def test_freeze_failure_stays_visible_after_next_frame(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(2);self.panel.apply()
        self.wait(lambda:self.panel.applied and self.panel.applied["plan_mode"]==2)
        self.panel.line("ERR capture_needs_fresh_stopped_target_at_row")
        frame=self.panel.last_frame
        self.wait(lambda:self.panel.last_frame>frame)
        self.assertIn("保持车辆静止",self.panel.status.text(),"冻结失败被普通帧刷新覆盖")
        self.assertIsNotNone(self.panel.click_canvas._image)
        self.assertIsNone(self.panel.snapshot)
        self.assertFalse(self.panel.points_button.isEnabled())

    def test_ipm_freeze_four_clicks_apply_manual_start_and_one_feed(self):
        self.connect();self.panel.plan_mode.setCurrentIndex(2);self.panel.apply()
        self.wait(lambda:self.panel.applied and self.panel.applied["plan_mode"]==2)
        self.assertFalse(self.panel.start_button.isEnabled())
        self.wait(lambda:self.panel.capture_button.isEnabled());self.panel.capture()
        self.wait(lambda:self.panel.snapshot is not None)
        self.assertEqual((self.panel.click_canvas._image.width(),self.panel.click_canvas._image.height()),(400,400))
        frame=self.panel.last_frame
        self.wait(lambda:self.panel.last_frame>frame)
        self.assertEqual((self.panel.click_canvas._image.width(),self.panel.click_canvas._image.height()),(400,400),"后续实时帧覆盖了冻结的逆透视图")
        canvas=self.panel.click_canvas
        for x,y in [(200,360),(100,260),(100,130),(200,60)]:
            pm=canvas.pixmap();left=(canvas.width()-pm.width())/2;top=(canvas.height()-pm.height())/2
            QTest.mouseClick(canvas,Qt.LeftButton,pos=QPoint(round(left+(x+.5)*pm.width()/400),round(top+(y+.5)*pm.height()/400)))
        self.assertEqual(len(self.panel.click_points),4)
        self.assertFalse(self.panel.start_button.isEnabled())
        self.wait(lambda:self.panel.points_button.isEnabled());self.panel.apply_points()
        self.wait(lambda:self.panel.start_button.isEnabled())
        self.assertEqual(len(self.debug.selected),8);self.assertFalse(self.debug.running)
        self.wait(lambda:"裁切下沿到点" in self.panel.plan_label.text())
        self.assertNotIn("先驶到P0",self.panel.click_label.text())
        self.assertEqual(self.http.requests,1)
        self.panel.start_cruise();self.wait(lambda:self.debug.running and not self.panel.drive_pending)
        self.assertFalse(self.panel.capture_button.isEnabled())
        self.panel.stop_cruise();self.wait(lambda:not self.debug.running and not self.panel.drive_pending)
        self.assertFalse(self.panel.start_button.isEnabled())

    def test_bad_four_point_coordinates_are_rejected(self):
        self.connect();data=dict(self.panel.last_info)
        data["plan"]={**data["plan"],"generated":True,"points_mm":[[0,0],[float("nan"),0],[1,2],[3,4]]}
        with self.assertRaises(ValueError):self.panel.line("BYPASS 5 "+json.dumps(data))

    def test_old_bypass_version_is_rejected(self):
        self.panel.host="127.0.0.1"
        for version in (1,3,4):
            with self.assertRaises(ValueError):self.panel.line(f'BYPASS_CONFIG {version} {{}}')
        self.assertFalse(self.panel.start_button.isEnabled())

    def test_main_images_stop_and_do_not_resubscribe_until_manual_connect(self):
        host=VisionHost();self.addCleanup(host.close);host.show_board_debug()
        panel=host.board_bypass_dialog.live;panel.debug_port=self.debug.server_address[1];panel.image_port=self.http.server_address[1]
        panel.host_edit.setText("127.0.0.1")
        image=np.zeros((120,160,3),np.uint8)
        host.raw_canvas.set_frame(image);host.board_debug_dialog.canvas.set_frame(image);host.source_mode="live"
        with patch.object(host.stream,"stop") as stop_raw,patch.object(host.stream,"start") as start_raw:
            panel.connect_source()
            self.wait(lambda:panel.overlay is not None)
            stop_raw.assert_called();self.assertFalse(host.stream_timer.isActive());self.assertFalse(host.workspace_tabs.isEnabled())
            self.assertIsNone(host.raw_canvas._image);self.assertIsNone(host.board_debug_dialog.canvas._image)
            host.connect_stream();start_raw.assert_not_called()
            panel.stop();self.assertTrue(host.workspace_tabs.isEnabled());self.assertIsNone(host.source_mode)
            start_raw.assert_not_called()

    def test_existing_ring_window_takeover_releases_bypass(self):
        host=VisionHost();self.addCleanup(host.close);host.show_board_debug()
        panel=host.board_bypass_dialog.live;panel.debug_port=self.debug.server_address[1];panel.image_port=self.http.server_address[1]
        panel.host_edit.setText("127.0.0.1");panel.connect_source()
        self.wait(lambda:panel.overlay is not None)
        host._ring_connection_active(True)
        self.assertFalse(panel._owns_connection);self.assertFalse(panel.timer.isActive())
        self.assertIsNone(panel.overlay)

if __name__=="__main__":unittest.main()
