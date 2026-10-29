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

    def test_stage1_replay_holds_a_until_current_p_nears_bottom(self):
        source = DATA.parent / "ring-left-video-20261026-SkhqXw/input-128.bin"
        if not source.is_file():
            self.skipTest("需要用户提供的左环岛原始二值录像帧")
        frames = np.fromfile(source, np.uint8).reshape(-1,120,160)
        self.assertEqual(len(frames),456)
        stages, held, last_a, last_p, near_since = [], 0, None, None, None
        near_y=92-self.engine.values()["p_exit_margin"]
        for number, frame in enumerate(frames):
            frame = frame.copy(); frame[:25] = 0; frame[93:] = 0
            saved = frame.copy()
            timestamp=1+round(number*1000/30)
            overlay, info = self.engine.process(frame, timestamp)
            np.testing.assert_array_equal(frame, saved)
            self.assertEqual(overlay.shape, (120,160,3))
            if stages and info["stage"] != stages[-1]:
                self.assertEqual(info["stage"],(stages[-1]+1)%8)
                if stages[-1] == 1:
                    self.assertGreaterEqual(last_p[1],near_y)
                    self.assertIsNotNone(near_since)
                    self.assertGreaterEqual(timestamp-near_since,80)
            if info["stage"] == 1:
                a=info["features"]["A"]
                if info["a_held"]:
                    self.assertEqual(a,last_a);held+=1
                elif a[0]>=0:last_a=a
                last_p=info["features"]["P"]
                if last_p[1]>=near_y:
                    if near_since is None:near_since=timestamp
                else:near_since=None
            stages.append(info["stage"])
        self.assertIn(1,stages);self.assertIn(2,stages)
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
        self.assertNotIn(1,tuned)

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


class BoardHandler(__import__("socketserver").StreamRequestHandler):
    def handle(self):
        self.wfile.write(b"BOARDVISION 4\n")
        for raw in self.rfile:
            command=raw.decode().strip();self.server.commands.append(command)
            if command=="RING_OPEN":
                if self.server.old:
                    self.wfile.write(b"ERR syntax\n");continue
                self.server.revision+=1
                reply="RING_CONFIG 1 "+json.dumps({"revision":self.server.revision,"values":self.server.values,"defaults":self.server.defaults,"scan":self.server.scan})
            elif command.startswith("RING_SET 1 "):
                values=list(map(int,command.split()[2:]));self.server.scan=values[:3]
                self.server.values=dict(zip(LIMITS,values[3:]));self.server.revision+=1
                reply="RING_CONFIG 1 "+json.dumps({"revision":self.server.revision,"values":self.server.values,"defaults":self.server.defaults,"scan":self.server.scan})
            elif command=="RING_GET":
                reply="RING 1 "+json.dumps(dict(self.server.result,revision=self.server.revision,values=self.server.values,scan=self.server.scan))
            else:reply="RING_CLOSED 1"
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
        self.server.commands=[];self.server.old=False;self.server.revision=0
        self.server.defaults={k:MINIMUMS.get(k,1) for k in LIMITS}
        self.server.defaults.update(p_exit_margin=8,p_track_step=18,entry_move=6)
        self.server.values=dict(self.server.defaults);self.server.scan=[27,6,18]
        self.server.result={"source":"board","stage":1,"frame":1234,"timestamp_ms":987654,
            "valid":True,"deviation":17.5,"target_y":55,"center_points":23,"patch_points":18,
            "reason":"BOARD_TEST","a_held":True,"features":{"A":[11,29],"P":[34,49]}}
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
            self.assertEqual(d.tabs.count(),7)
            self.assertEqual(d.last_info,self.server.result|{"revision":1,"values":self.server.values,"scan":self.server.scan})
            self.assertIn("17.5",d.result_label.text());self.assertIn("1234",d.status_label.text())
            self.assertIn("A沿用",d.feature_label.text());self.assertEqual(d.spins["p_exit_margin"].value(),8)
            self.assertFalse(hasattr(d,"engine"))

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
        self.assertTrue(any(c.startswith("RING_SET 1 ") for c in self.server.commands))
        self.assertFalse(any(c.startswith(("SET4","SAVE4","ARM","DRIVE")) for c in self.server.commands))

    def test_save_uses_board_readback_and_load_only_edits(self):
        self.connect();d=self.dialog
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp,patch("ring_debug_dialog.PARAMETER_FILE",Path(tmp)/"p.json"):
            d.spins["entry_move"].setValue(19);d.scan_spins[0].setValue(30);d.save()
            data=json.loads((Path(tmp)/"p.json").read_text())
            self.assertEqual(data["values"]["entry_move"],6);self.assertEqual(data["scan"],[27,6,18])
            data["values"]["entry_move"]=13;data["values"].pop("p_exit_margin");data["values"].pop("p_track_step")
            (Path(tmp)/"p.json").write_text(json.dumps(data));d.load()
            self.assertEqual(d.spins["entry_move"].value(),13)
            self.assertEqual(self.server.values["entry_move"],6)
            self.assertEqual(d.spins["p_exit_margin"].value(),8)
            (Path(tmp)/"p.json").write_text('{"version":1,"values":{},"scan":[27,6,18]}');d.load()
            self.assertIn("读取失败",d.status_label.text())

    def test_old_board_is_refused_without_computer_fallback(self):
        self.server.old=True;self.dialog.host_edit.setText("127.0.0.1");self.dialog.connect_source()
        self.wait_for(lambda:"需要更新main" in self.dialog.status_label.text())
        self.assertIsNone(self.dialog.last_info);self.assertFalse(self.dialog._ready)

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


if __name__ == "__main__":unittest.main()
