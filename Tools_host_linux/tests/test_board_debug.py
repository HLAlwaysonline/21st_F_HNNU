"""Real recording and independent GUI replay. No board/network/control dependency."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import FrameCanvas, VisionHost
from board_debug_core import BoardEngine, LIBRARY, PARAMETERS, camera_binary
from board_debug_dialog import BoardDebugDialog
VIDEO=Path('/home/hl/图片/智能车/视频录像/vision_20261101_190819.avi')

@unittest.skipUnless(LIBRARY.is_file() and VIDEO.is_file(),"需要已构建引擎与用户117帧手推录像")
class BoardDebugTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def dialog(self):
        dialog=BoardDebugDialog(FrameCanvas);self.addCleanup(dialog.close)
        self.addCleanup(lambda: dialog.engine.close() if dialog.engine else None)
        dialog.load_video(VIDEO);self.wait_replay(dialog)
        self.assertIsNotNone(dialog.last_info,dialog.status.text())
        return dialog

    def wait_replay(self,dialog):
        for _ in range(300):
            if dialog.target is None:return
            QTest.qWait(10)
        self.fail("回放重算超时")

    def test_video_timeline_seek_back_and_parameter_replay(self):
        d=self.dialog();self.assertEqual(d.index,0)
        d.seek(116);self.wait_replay(d);self.assertEqual(d.last_info['stage'],5)
        d.seek(39);self.wait_replay(d);self.assertEqual(d.last_info['stage'],3)
        snapshot=dict(d.last_info)
        d.seek(38);self.wait_replay(d);d.step();self.assertEqual(d.last_info,snapshot)
        d.seek(35);self.wait_replay(d);self.assertEqual(d.last_info['stage'],2)
        d.spins['near_y'].setValue(70);self.assertTrue(d.dirty);self.assertFalse(d.play.isEnabled())
        d.apply();self.wait_replay(d);self.assertEqual(d.last_info['stage'],1)
        d.seek(0);self.wait_replay(d);self.assertEqual(d.last_info['stage'],0)

    def test_play_pause_close_release_video_and_no_build_while_loaded(self):
        d=self.dialog();d.toggle_play();self.assertTrue(d.timer.isActive())
        QTest.qWait(130);d.pause();self.assertGreater(d.index,0)
        self.assertFalse(d.build_button.isEnabled())
        d.close();self.assertIsNone(d.capture);self.assertFalse(d.timer.isActive())
        d.load_video(VIDEO);self.wait_replay(d);self.assertEqual(d.index,0)

    def test_invalid_input_and_config_leave_engine_usable(self):
        e=BoardEngine();self.addCleanup(e.close)
        with self.assertRaises(ValueError):camera_binary(np.zeros((68,160,3),np.uint8))
        with self.assertRaises(ValueError):camera_binary(np.full((120,160,3),128,np.uint8))
        with self.assertRaises(ValueError):e.process(np.full((120,160),128,np.uint8),1)
        values={k:v for k,_,_,_,v in PARAMETERS};values['near_y']=85;values['side_y']=84
        with self.assertRaises(ValueError):e.configure(**values)
        c=cv2.VideoCapture(str(VIDEO));ok,f=c.read();c.release();self.assertTrue(ok)
        e.process(camera_binary(f),1)

    def test_menu_opens_separate_dialog_without_releasing_board_connection(self):
        host=VisionHost();self.addCleanup(host.close)
        with patch.object(host.board_debug_dialog,'disconnect_board') as disconnect:
            host.show_board_debug()
            self.assertTrue(host.board_bypass_dialog.isVisible())
            self.assertIsNone(host.board_bypass_dialog.capture)
            disconnect.assert_not_called()
        host.close();self.assertFalse(host.board_bypass_dialog.isVisible())

if __name__=='__main__':unittest.main()
