"""Offline replay plus board-only TCP tuning/display and connection handoff."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from app import FrameCanvas, VisionHost
from ring_debug_core import RingEngine, DATA, LIMITS, LIBRARY, MINIMUMS
from ring_debug_dialog import RingDebugDialog


@unittest.skipUnless(LIBRARY.is_file(), "先运行ring_debug_core.py --build构建电脑引擎")
class RingCoreTests(unittest.TestCase):
    def setUp(self):
        self.engine = RingEngine()
        self.addCleanup(self.engine.close)

    def test_six_stage_replay_uses_shared_processor_and_holds_a(self):
        source = DATA.parent / "ring-left-video-20261026-SkhqXw/input-128.bin"
        if not source.is_file():
            self.skipTest("需要用户提供的左环岛原始二值录像帧")
        frames = np.fromfile(source, np.uint8).reshape(-1,120,160)
        self.assertEqual(len(frames),456)
        stages, held, last_a = [], 0, None
        for number, frame in enumerate(frames):
            frame = frame.copy(); frame[:25] = 0; frame[93:] = 0
            saved = frame.copy()
            timestamp=1+round(number*1000/30)
            overlay, info = self.engine.process(frame, timestamp)
            np.testing.assert_array_equal(frame, saved)
            self.assertEqual(overlay.shape, (120,160,3))
            self.assertEqual(info["source"],"offline")
            self.assertIn(info["stage"],range(7))
            self.assertEqual(set(info["features"]),{"A","P","V","IV","OV"})
            if stages and info["stage"] != stages[-1]:
                self.assertEqual(info["stage"],(stages[-1]+1)%7)
            if info["stage"] == 2:
                a=info["features"]["A"]
                if info["a_held"]:
                    self.assertEqual(a,last_a);held+=1
                elif a[0]>=0:last_a=a
            stages.append(info["stage"])
        self.assertIn(1,stages);self.assertIn(2,stages);self.assertIn(3,stages)
        self.assertGreater(held,0)

    def test_tuned_entry_threshold_really_changes_cpp_decision(self):
        source = DATA.parent / "ring-left-video-20261026-SkhqXw/input-128.bin"
        if not source.is_file():
            self.skipTest("需要用户提供的左环岛原始二值录像帧")
        frames = np.fromfile(source,np.uint8).reshape(-1,120,160)[:70]
        normal, tuned = [], []
        for i, frame in enumerate(frames):
            image=frame.copy();image[:25]=0;image[93:]=0
            normal.append(self.engine.process(image,1+round(i*1000/30))[1]["stage"])
        values=self.engine.values();values["p_prominence"]=80
        self.engine.configure(values)
        self.assertEqual(self.engine.values()["p_prominence"],80)
        for i, frame in enumerate(frames):
            image=frame.copy();image[:25]=0;image[93:]=0
            tuned.append(self.engine.process(image,1+round(i*1000/30))[1]["stage"])
        self.assertIn(1,normal)
        self.assertNotIn(1,tuned)  # 远处仍须有黑岛形状证据，不能只凭A和直边判断环岛。
        self.assertNotIn(2,tuned)  # 近处P也未达到阈值时，不能确认AP补线。

    def test_a_near_row_delays_ap_without_locking_far_p(self):
        source=DATA.parent / "ring-six-stages-20261029/reference-input-128.bin"
        if not source.is_file():self.skipTest("需要左环岛原始二值录像帧")
        frames=np.fromfile(source,np.uint8).reshape(-1,120,160)[:55]
        first=[]
        for near_y in (65,70):
            values=self.engine.values();values["a_near_y"]=near_y
            self.engine.configure(values);transition=None
            for i,frame in enumerate(frames):
                image=frame.copy();image[:25]=0;image[93:]=0
                info=self.engine.process(image,1+round(i*1000/30))[1]
                if info["stage"]==1:
                    self.assertEqual(info["features"]["P"],[-1,-1]);self.assertEqual(info["patch_points"],0)
                    self.assertEqual(info["selected_boundary"],"Right")
                if info["stage"]==2 and transition is None:
                    transition=i;self.assertGreaterEqual(info["features"]["A"][1],near_y)
            self.assertIsNotNone(transition);first.append(transition)
        self.assertGreater(first[1],first[0])

    def test_invalid_input_and_parameters_are_rejected_before_mutating(self):
        values=self.engine.values()
        for key in LIMITS:
            bad=dict(values);bad[key]=LIMITS[key]+1
            with self.assertRaises(ValueError):self.engine.configure(bad)
            self.assertEqual(values,self.engine.values())
        for key, minimum in MINIMUMS.items():
            bad=dict(values);bad[key]=minimum-1
            with self.assertRaises(ValueError):self.engine.configure(bad)
            self.assertEqual(values,self.engine.values())
        for frame in (np.zeros((10,10),np.uint8), np.full((120,160),127,np.uint8)):
            with self.assertRaises(ValueError):self.engine.process(frame,1)

    def test_right_mirror_runs_all_six_stages_with_right_route_json(self):
        source=DATA.parent / "ring-six-stages-20261029/reference-input-128.bin"
        if not source.is_file():self.skipTest("需要原始参考二值录像帧")
        states=[];exit_seen=False
        for i,frame in enumerate(np.fromfile(source,np.uint8).reshape(-1,120,160)):
            image=np.ascontiguousarray(frame[:,::-1]);image[:25]=0;image[93:]=0
            info=self.engine.process(image,1+round(i*1000/30))[1]
            if not states or states[-1]!=info["stage"]:states.append(info["stage"])
            if info["stage"]:
                self.assertEqual(info["side"],"right");self.assertTrue(info["valid"])
            if info["stage"] in (3,5):self.assertEqual(info["selected_route"],"right")
            if info["stage"]==6:
                exit_seen=exit_seen or info["features"]["OV"][0]>=0
                self.assertEqual(info["selected_route"],"straight" if exit_seen else "right")
        self.assertEqual(states,[0,1,2,3,4,5,6,0])


class BoardHandler(__import__("socketserver").StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"BOARDVISION 5\n")
        for raw in self.rfile:
            command=raw.decode().strip();self.server.commands.append(command)
            if command=="RING_OPEN":
                if self.server.old:
                    self.wfile.write(b"ERR syntax\n");continue
                self.server.revision+=1
                reply=f"RING_CONFIG {self.server.protocol} "+json.dumps({"revision":self.server.revision,"values":self.server.values,"defaults":self.server.defaults,"scan":self.server.scan,"drive":self.server.result.get("drive")})
            elif command.startswith("RING_SET 2 "):
                values=list(map(int,command.split()[2:]));self.server.scan=values[:3]
                self.server.values=dict(zip(LIMITS,values[3:]));self.server.revision+=1
                reply="RING_CONFIG 2 "+json.dumps({"revision":self.server.revision,"values":self.server.values,"defaults":self.server.defaults,"scan":self.server.scan,"drive":self.server.result.get("drive")})
            elif command.startswith("RING_CRUISE "):
                drive=self.server.result["drive"]
                drive["running"]=command=="RING_CRUISE 1"
                drive["reason"]="running" if drive["running"] else "stopped"
                reply="RING_DRIVE 1 "+json.dumps(drive)
            elif command=="RING_GET":
                reply="RING 2 "+json.dumps(dict(self.server.result,revision=self.server.revision,values=self.server.values,scan=self.server.scan))
            else:reply="RING_CLOSED 2"
            try:self.wfile.write((reply+"\n").encode())
            except (BrokenPipeError,ConnectionResetError):return


class RingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt=QApplication.instance() or QApplication([])

    def setUp(self):
        import socketserver
        self.server=socketserver.ThreadingTCPServer(("127.0.0.1",0),BoardHandler)
        self.server.daemon_threads=True
        self.server.commands=[];self.server.old=False;self.server.protocol=2;self.server.revision=0
        self.server.defaults={k:MINIMUMS.get(k,1) for k in LIMITS}
        self.server.defaults.update(p_exit_margin=8,p_track_step=18,entry_move=6)
        self.server.values=dict(self.server.defaults);self.server.scan=[27,6,18]
        self.server.result={"source":"board","stage":2,"side":"left","frame":1234,"timestamp_ms":987654,
            "valid":True,"deviation":17.5,"target_y":55,"center_points":23,"patch_points":18,
            "outer_points":0,"reason":"BOARD_TEST","a_held":True,"p_held":False,
            "features":{"A":[11,29],"P":[34,49],"V":[-1,-1],"IV":[-1,-1],"OV":[-1,-1]},
            "drive":{"supported":True,"running":False,"powered":True,"speed_mps":0.83,
                     "reason":"stopped","left_pwm":0,"right_pwm":0}}
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.dialog=RingDebugDialog(FrameCanvas,debug_port=self.server.server_address[1])
        self.dialog.show();QTest.qWait(10)
        self.stream_start=patch.object(self.dialog.stream,"start");self.stream_start.start()
        self.addCleanup(self.stream_start.stop)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.dialog.close();self.server.shutdown();self.server.server_close();self.thread.join()

    def wait_for(self,predicate):
        end=time.monotonic()+2
        while not predicate() and time.monotonic()<end:QTest.qWait(10)
        self.assertTrue(predicate(),self.dialog.status_label.text())

    def connect(self):
        self.dialog.host_edit.setText("127.0.0.1");self.dialog.connect_source()
        self.wait_for(lambda:self.dialog.last_info is not None)

    def test_values_and_results_come_from_board_without_local_engine(self):
        with patch("ring_debug_core.RingEngine",side_effect=AssertionError("不得运行电脑算法")):
            self.connect()
            d=self.dialog
            self.assertEqual(d.tabs.count(),6)
            self.assertEqual(d.last_info,self.server.result|{"revision":1,"values":self.server.values,"scan":self.server.scan,"drive":self.server.result.get("drive")})
            self.assertIn("17.5",d.result_label.text());self.assertIn("1234",d.status_label.text())
            self.assertIn("A沿用",d.feature_label.text());self.assertEqual(d.spins["p_exit_margin"].value(),8)
            self.assertFalse(hasattr(d,"engine"))

    def test_cruise_speed_tracks_board_applied_parameters_without_starting(self):
        self.connect();d=self.dialog
        self.assertIn("0.830",d.cruise_start.text())
        self.server.result["drive"]["speed_mps"]=.97
        self.wait_for(lambda:"0.970" in d.cruise_start.text())
        self.assertIn("0.970",d.cruise_status.text())
        self.assertFalse(any(c.startswith("RING_CRUISE") for c in self.server.commands))
        for bad in (float("nan"),float("inf"),0,-.1,7.01,True):
            with self.assertRaises(ValueError):d._drive_state(dict(self.server.result["drive"],speed_mps=bad))

    def test_missing_gear2_and_busy_open_are_explained(self):
        self.dialog._line("ERR gear_uncalibrated")
        self.assertIn("标定并保存二档",self.dialog.status_label.text())
        self.dialog._line("ERR busy")
        self.assertIn("停车",self.dialog.status_label.text())

    def test_second_outer_v_displays_straight_exit_from_board(self):
        self.server.result.update(stage=6, selected_route="straight", selected_boundary="Right",
            selection_reason="EXIT_STRAIGHT", candidate_left_points=0, candidate_right_points=52)
        self.server.result["features"]["OV"]=[59,50]
        self.connect()
        self.assertIn("出口直行，参考右边界",self.dialog.result_label.text())
        self.assertIn("板端仅计算所选路线",self.dialog.result_label.text())
        self.assertIn("出环V=(59, 50)",self.dialog.feature_label.text())

    def test_exit_turn_before_v_displays_left_route_from_board(self):
        self.server.result.update(stage=6,selected_route="left",selected_boundary="Left",
            selection_reason="EXIT_TURN_LEFT",candidate_left_points=32,candidate_right_points=0)
        self.connect()
        self.assertIn("出口左转，参考左边界",self.dialog.result_label.text())
        self.assertNotIn("出口直行",self.dialog.result_label.text())
        self.assertIn("转向出口后直行出环",self.dialog.stage_label.text())

    def test_ap_phase_displays_straight_before_entry(self):
        self.server.result.update(stage=2,selected_route="straight",selected_boundary="Right",
            selection_reason="APPROACH_STRAIGHT",candidate_left_points=0,candidate_right_points=43)
        self.connect()
        self.assertIn("入环前直行，参考右边界",self.dialog.result_label.text())
        self.assertIn("A/P补线保持直行",self.dialog.stage_label.text())
        self.assertTrue(self.dialog.spins["p_exit_margin"].isHidden())

    def test_apply_sends_all_thresholds_then_waits_for_board_revision(self):
        self.connect();d=self.dialog
        d.spins["entry_move"].setValue(19)
        self.assertEqual(self.server.values["entry_move"],6)
        self.wait_for(lambda:not d._pending)
        self.assertTrue(d.apply())
        self.assertIsNone(d.last_info)
        self.wait_for(lambda:d.last_info is not None and d.last_info["revision"]==2)
        self.assertEqual(d.applied["entry_move"],19)
        self.assertEqual(self.server.values["entry_move"],19)
        self.assertTrue(any(c.startswith("RING_SET 2 ") for c in self.server.commands))
        self.assertFalse(any(c.startswith(("SET5","SAVE5","ARM","DRIVE")) for c in self.server.commands))

    def test_save_uses_board_readback_and_load_only_edits(self):
        self.connect();d=self.dialog
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp,patch("ring_debug_dialog.PARAMETER_FILE",Path(tmp)/"p.json"):
            d.spins["entry_move"].setValue(19);d.scan_spins[0].setValue(30);d.save()
            data=json.loads((Path(tmp)/"p.json").read_text())
            self.assertEqual(data["version"],2)
            self.assertEqual(data["values"]["entry_move"],6);self.assertEqual(data["scan"],[27,6,18])
            data["values"]["entry_move"]=13
            (Path(tmp)/"p.json").write_text(json.dumps(data));d.load()
            self.assertEqual(d.spins["entry_move"].value(),13)
            self.assertEqual(self.server.values["entry_move"],6)
            self.assertEqual(d.spins["p_exit_margin"].value(),8)
            data["values"].pop("p_exit_margin")
            (Path(tmp)/"p.json").write_text(json.dumps(data));d.load()
            self.assertIn("读取失败",d.status_label.text())

    def test_old_seven_stage_parameters_are_neither_loaded_nor_overwritten(self):
        self.connect();d=self.dialog
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp,patch("ring_debug_dialog.PARAMETER_FILE",Path(tmp)/"p.json"):
            filename=Path(tmp)/"p.json"
            old='{"version":1,"values":{"entry_move":37},"scan":[27,6,18]}'
            filename.write_text(old);before={k:s.value() for k,s in d.spins.items()}
            d.load();self.assertIn("旧七阶段参数不能直接套用",d.status_label.text())
            self.assertEqual(before,{k:s.value() for k,s in d.spins.items()})
            d.save();self.assertIn("旧七阶段参数不能直接套用",d.status_label.text())
            self.assertEqual(filename.read_text(),old)

    def test_old_board_is_refused_without_computer_fallback(self):
        self.server.old=True;self.dialog.host_edit.setText("127.0.0.1");self.dialog.connect_source()
        self.wait_for(lambda:"需要更新main" in self.dialog.status_label.text())
        self.assertIsNone(self.dialog.last_info);self.assertFalse(self.dialog._ready)

    def test_old_seven_stage_protocol_is_refused_before_setting_parameters(self):
        self.server.protocol=1;self.dialog.host_edit.setText("127.0.0.1");self.dialog.connect_source()
        self.wait_for(lambda:"旧七阶段板端" in self.dialog.status_label.text())
        self.assertIsNone(self.dialog.last_info);self.assertFalse(self.dialog._ready)
        self.assertFalse(any(c.startswith("RING_SET") for c in self.server.commands))

    def test_right_entry_and_exit_v_are_shown_as_board_results(self):
        self.server.result.update(stage=3,side="right",valid=True,a_held=False,reason="RING_SELECTED_55",
            selected_route="right",selected_boundary="Right",selection_reason="ENTRY_KEEP_RIGHT")
        self.connect();d=self.dialog
        self.assertIn("右环",d.stage_label.text());self.assertNotIn("未启用",d.stage_label.text())
        self.assertIn("右向路线，参考右边界",d.result_label.text())
        self.server.result.update(stage=6,side="right",p_held=False,outer_points=17,selection_reason="EXIT_TURN_RIGHT")
        self.wait_for(lambda:d.last_info is not None and d.last_info["stage"]==6)
        self.assertIn("出口右转，参考右边界",d.result_label.text())
        self.assertIn("出环V",d.feature_label.text());self.assertNotIn("P=",d.feature_label.text())
        self.assertIn("外环扫线17点",d.result_label.text())
        self.assertTrue(d.spins["exit_p_track_step"].isHidden())
        self.server.result.update(selected_route="straight",selected_boundary="Left",selection_reason="EXIT_STRAIGHT")
        self.wait_for(lambda:"出口直行，参考左边界" in d.result_label.text())

    def test_close_releases_mode_and_stops_polling(self):
        self.connect();d=self.dialog
        d.close();QTest.qWait(30);count=len(self.server.commands);QTest.qWait(250)
        self.assertEqual(len(self.server.commands),count);self.assertFalse(d.timer.isActive())
        self.assertFalse(d._owns_connection);self.assertIsNone(d.last_info)

    def test_stalled_board_frame_clears_results_and_invalid_address_is_rejected(self):
        self.connect();d=self.dialog;d.timer.stop();d.last_frame_at=time.monotonic()-2
        d.poll();self.assertIsNone(d.last_info);self.assertIn("未更新",d.result_label.text())
        d.stop();d.host_edit.setText("rtsp://127.0.0.1/live");d.connect_source()
        self.assertFalse(d._owns_connection)

    def test_main_window_hands_off_only_diagnostic_connection_and_restores(self):
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp,patch("app.QSettings") as settings,patch("teleop_panel.DEFAULT_CONFIG_PATH",Path(tmp)/"cruise.json"):
            settings.return_value.value.return_value=None
            host=VisionHost()
            try:
                host.board_debug_dialog._want_connection=True
                with patch.object(host.board_debug_dialog,"connect_board") as reconnect,patch.object(host.teleop_panel,"disarm") as motor:
                    host._ring_connection_active(True)
                    self.assertFalse(host.board_debug_dialog._want_connection)
                    host._ring_connection_active(False);reconnect.assert_called_once();motor.assert_not_called()
                    self.assertFalse(host.board_debug_dialog._initial_state)
            finally:host.close()


    def test_ring_cruise_explicit_start_stop_and_no_auto_resume(self):
        self.connect();d=self.dialog
        self.assertNotIn("RING_CRUISE 1",self.server.commands)
        self.wait_for(lambda:d.cruise_start.isEnabled())
        d.start_cruise();self.wait_for(lambda:d._drive["running"])
        self.assertFalse(d.apply_button.isEnabled())
        self.assertIn("RING_CRUISE 1",self.server.commands)
        d.stop_cruise();self.wait_for(lambda:not d._drive["running"])
        self.assertIn("RING_CRUISE 0",self.server.commands)
        starts=self.server.commands.count("RING_CRUISE 1")
        self.server.result["valid"]=False;QTest.qWait(150)
        self.assertFalse(d.cruise_start.isEnabled())
        self.server.result["valid"]=True;QTest.qWait(150)
        self.assertEqual(self.server.commands.count("RING_CRUISE 1"),starts)

    def test_old_main_cannot_start_ring_cruise(self):
        self.server.result.pop("drive");self.connect()
        self.assertFalse(self.dialog.cruise_start.isEnabled())
        self.assertIn("更新",self.dialog.cruise_status.text())
        self.assertNotIn("RING_CRUISE 1",self.server.commands)

    def test_hide_releases_running_ring_cruise(self):
        self.connect();d=self.dialog
        self.wait_for(lambda:d.cruise_start.isEnabled())
        d.start_cruise();self.wait_for(lambda:d._drive["running"])
        d.hide();QTest.qWait(100)
        self.assertIn("RING_CLOSE",self.server.commands)
        self.assertIsNone(d._drive)
        d.show();QTest.qWait(100)
        self.assertEqual(self.server.commands.count("RING_CRUISE 1"),1)

    def test_space_stops_cruise_and_minimize_closes_owner(self):
        from PySide6.QtCore import Qt
        self.connect();d=self.dialog
        self.wait_for(lambda:d.cruise_start.isEnabled())
        d.start_cruise();self.wait_for(lambda:d._drive["running"])
        d.activateWindow();d.setFocus();QTest.qWait(20)
        QTest.keyClick(d,Qt.Key_Space)
        self.wait_for(lambda:not d._drive["running"])
        self.assertIn("RING_CRUISE 0",self.server.commands)
        d.showMinimized();QTest.qWait(100)
        self.assertIn("RING_CLOSE",self.server.commands)
        self.assertIsNone(d._drive)

    def test_check_mode_disables_powered_start(self):
        self.server.result["drive"]["powered"]=False
        self.connect()
        self.assertFalse(self.dialog.cruise_start.isEnabled())
        self.assertIn("无动力",self.dialog.cruise_status.text())

    def test_telemetry_poll_keeps_start_button_stable_and_click_is_queued(self):
        self.connect();d=self.dialog
        self.wait_for(lambda:d.cruise_start.isEnabled())
        d.timer.stop()
        self.wait_for(lambda:not d._pending)
        # 本帧始终有效，真实TCP的GET等待不能让按钮按100ms周期变灰。
        for _ in range(5):
            d.poll();self.assertTrue(d._pending)
            self.assertTrue(d.cruise_start.isEnabled(),"telemetry GET must not disable the start button")
            self.wait_for(lambda:not d._pending)
        d.poll();self.assertTrue(d._pending)
        d.cruise_start.click()
        self.assertEqual(d._drive_pending,"start")
        self.assertFalse(d.cruise_start.isEnabled())
        self.wait_for(lambda:not d._pending)
        d.poll()
        self.wait_for(lambda:d._drive["running"])
        self.assertEqual(self.server.commands.count("RING_CRUISE 1"),1)

    def test_queued_start_is_cancelled_if_current_target_becomes_invalid(self):
        self.connect();d=self.dialog;d.timer.stop()
        self.wait_for(lambda:not d._pending)
        d.poll();d.cruise_start.click()
        self.assertEqual(d._drive_pending,"start")
        self.wait_for(lambda:not d._pending)
        # 启动发出前收到无效目标；恢复后也不能复活这次排队请求。
        data=dict(self.server.result,valid=False,revision=self.server.revision,
                  values=self.server.values,scan=self.server.scan)
        d._line("RING 2 "+json.dumps(data));d.poll()
        self.assertIsNone(d._drive_pending)
        self.assertIn("取消",d.cruise_status.text())
        data["valid"]=True;d._line("RING 2 "+json.dumps(data));d.poll();QTest.qWait(30)
        self.assertNotIn("RING_CRUISE 1",self.server.commands)

    def test_stop_cancels_start_queued_behind_query(self):
        self.connect();d=self.dialog;d.timer.stop()
        self.wait_for(lambda:not d._pending)
        d.poll();d.cruise_start.click();self.assertEqual(d._drive_pending,"start")
        d.stop_cruise()
        self.wait_for(lambda:d._drive_pending is None)
        d.poll();QTest.qWait(30)
        self.assertIn("RING_CRUISE 0",self.server.commands)
        self.assertNotIn("RING_CRUISE 1",self.server.commands)

if __name__ == "__main__":unittest.main()
