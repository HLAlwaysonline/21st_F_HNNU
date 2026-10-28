"""Real C++ replay, isolated Qt controls, and live lossless HTTP input."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
from binary_stream import PGM_HEADER
from ring_debug_core import RingEngine, DATA, LIMITS, LIBRARY, MINIMUMS
from ring_debug_dialog import RingDebugDialog


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.paths.append(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "image/x-portable-graymap")
        self.send_header("Content-Length", str(len(self.server.body)))
        self.end_headers()
        self.wfile.write(self.server.body)

    def log_message(self, *_):
        pass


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
                    self.assertGreaterEqual(last_p[1],84)
                    self.assertIsNotNone(near_since)
                    self.assertGreaterEqual(timestamp-near_since,80)
            if info["stage"] == 1:
                a=info["features"]["A"]
                if info["a_held"]:
                    self.assertEqual(a,last_a);held+=1
                elif a[0]>=0:last_a=a
                last_p=info["features"]["P"]
                if last_p[1]>=84:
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


@unittest.skipUnless(LIBRARY.is_file(), "先运行ring_debug_core.py --build构建电脑引擎")
class RingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt=QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog=RingDebugDialog(FrameCanvas)
        self.dialog.show();QTest.qWait(10)
        self.addCleanup(self.dialog.close)

    def test_stage_pages_apply_and_restore_only_local_engine(self):
        d=self.dialog
        self.assertEqual(d.tabs.count(),7)
        defaults=d.engine.values()
        d.spins["entry_move"].setValue(19)
        self.assertEqual(d.engine.values()["entry_move"],6)
        self.assertTrue(d.apply())
        self.assertEqual(d.engine.values()["entry_move"],19)
        d.tabs.setCurrentIndex(6)
        self.assertIsNone(d.last_info)
        d.restore_defaults()
        self.assertEqual(d.engine.values(),defaults)

    def test_saved_parameters_roundtrip(self):
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp, patch("ring_debug_dialog.PARAMETER_FILE",Path(tmp)/"params.json"):
            d=self.dialog
            d.spins["entry_move"].setValue(13);d.save()
            d.restore_defaults();d.load()
            self.assertEqual(d.spins["entry_move"].value(),13)
            self.assertEqual(d.engine.values()["entry_move"],13)

    def test_old_parameters_keep_values_and_supply_new_stage1_defaults(self):
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp, patch("ring_debug_dialog.PARAMETER_FILE",Path(tmp)/"params.json"):
            d=self.dialog
            values=d.engine.values();values.pop("p_exit_margin");values.pop("p_track_step")
            values["entry_move"]=13
            (Path(tmp)/"params.json").write_text(json.dumps({"version":1,"values":values,"scan":[27,6,18]}))
            d.load()
            self.assertEqual(d.engine.values()["entry_move"],13)
            self.assertEqual(d.engine.values()["p_exit_margin"],8)
            self.assertEqual(d.engine.values()["p_track_step"],18)
            self.assertEqual(d.spins["p_exit_margin"].minimum(),3)
            (Path(tmp)/"params.json").write_text('{"version":1,"values":{},"scan":[27,6,18]}')
            d.load();self.assertIn("读取失败",d.status_label.text())
            self.assertEqual(d.engine.values()["entry_move"],13)

    def test_stale_image_is_cleared_and_invalid_address_does_not_connect(self):
        d=self.dialog
        with patch.object(d.stream,"start") as start:
            d.host_edit.setText("rtsp://127.0.0.1/stream");d.connect_source()
            start.assert_not_called()
        d.last_info={"valid":True};d.last_frame_at=1
        with patch.object(d.stream,"latest",return_value=(0,None,"等待输入")), \
                patch("ring_debug_dialog.time.monotonic",return_value=3):
            d.poll()
        self.assertIsNone(d.last_info)
        self.assertIn("不可用",d.result_label.text())
        self.assertIn("未更新",d.status_label.text())

    def test_live_http_frames_are_processed_and_close_stops_requests(self):
        frame=np.zeros((120,160),np.uint8);frame[25:93,30:131]=255
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        server.body=PGM_HEADER+frame.tobytes();server.paths=[]
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            d=self.dialog;d.host_edit.setText(f"http://127.0.0.1:{server.server_port}/stream")
            d.connect_source()
            end=time.monotonic()+3
            while d.last_info is None and time.monotonic()<end:QTest.qWait(10)
            self.assertIsNotNone(d.last_info,d.status_label.text())
            self.assertTrue(d.last_info["valid"])
            self.assertEqual(set(server.paths),{"/binary.pgm"})
            d.close();QTest.qWait(30);count=len(server.paths);QTest.qWait(200)
            self.assertEqual(count,len(server.paths));self.assertFalse(d.timer.isActive())
            self.assertIsNone(d.last_info)
        finally:
            self.dialog.stop();server.shutdown();server.server_close();thread.join()

    def test_main_window_entry_reuses_dialog_without_board_or_motor_writes(self):
        DATA.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp, patch("app.QSettings") as settings, \
                patch("teleop_panel.DEFAULT_CONFIG_PATH",Path(tmp)/"cruise.json"):
            settings.return_value.value.return_value=None
            host=VisionHost()
            try:
                with patch.object(host.board_debug_dialog.socket,"write") as board_write, \
                        patch.object(host.teleop_panel,"disarm") as motor_write:
                    host.show_ring_debug();first=host.ring_debug_dialog
                    host.show_ring_debug()
                    self.assertIs(host.ring_debug_dialog,first)
                    self.assertTrue(first.isWindow())
                    first.apply();first.close()
                    board_write.assert_not_called();motor_write.assert_not_called()
            finally:host.close()


if __name__ == "__main__":unittest.main()
