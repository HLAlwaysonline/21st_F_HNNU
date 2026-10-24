"""Actual loopback HTTP snapshots; no camera or motor is contacted."""
import os,sys,time,threading,unittest,subprocess,tempfile
import cv2
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from unittest.mock import patch
import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from binary_stream import BinarySnapshotStream,PGM_HEADER
from app import VisionHost
from Tools_host_linux.tests.test_board_vision_panel import FakeVisionBoard


class BinaryHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.paths.append(self.path)
        body,mime=self.server.body,self.server.mime
        self.send_response(200)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body[:7]);self.wfile.flush()
            self.wfile.write(body[7:])
        except OSError:pass
    def log_message(self,*args):pass


class BinaryStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.qt=QApplication.instance() or QApplication([])
    def setUp(self):
        self.cruise_storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.cruise_storage.cleanup)
        self.cruise_path_patch = patch("teleop_panel.DEFAULT_CONFIG_PATH", Path(self.cruise_storage.name)/"cruise.json")
        self.cruise_path_patch.start()
        self.addCleanup(self.cruise_path_patch.stop)
        self.frame=np.zeros((120,160),np.uint8)
        self.frame[10:89,33:144]=255
        self.http=ThreadingHTTPServer(("127.0.0.1",0),BinaryHandler)
        self.http.body=PGM_HEADER+self.frame.tobytes()
        self.http.mime="image/x-portable-graymap"
        self.http.paths=[]
        self.worker=threading.Thread(target=self.http.serve_forever,daemon=True)
        self.worker.start()
        self.url=f"http://127.0.0.1:{self.http.server_port}/binary.pgm"
        self.stream=BinarySnapshotStream()
    def tearDown(self):
        self.stream.stop();QTest.qWait(10)
        self.http.shutdown();self.http.server_close();self.worker.join()
    def wait_for(self,predicate):
        end=time.monotonic()+2
        while not predicate() and time.monotonic()<end:QTest.qWait(5)
        self.assertTrue(predicate(),self.stream.latest(-1)[2])
    def test_exact_pixels_refresh_and_stop(self):
        self.stream.start(self.url)
        self.wait_for(lambda:self.stream.latest(0)[1] is not None)
        seq,frame,status=self.stream.latest(0)
        np.testing.assert_array_equal(frame,self.frame)
        self.assertIn("无损",status)
        self.http.body=PGM_HEADER+(255-self.frame).tobytes()
        self.wait_for(lambda:self.stream.latest(seq)[0]>seq)
        np.testing.assert_array_equal(self.stream.latest(seq)[1],255-self.frame)
        self.stream.stop();count=len(self.http.paths);QTest.qWait(150)
        self.assertEqual(len(self.http.paths),count)
        self.assertIsNone(self.stream.latest(-1)[1])
    def test_wrong_server_and_nonbinary_are_rejected_not_thresholded(self):
        self.http.mime="text/html";self.http.body=b"<html>old firmware</html>"
        self.stream.start(self.url)
        self.wait_for(lambda:"请更新板端程序" in self.stream.latest(-1)[2])
        self.assertIsNone(self.stream.latest(-1)[1])
        self.http.mime="image/x-portable-graymap"
        pixels=self.frame.copy();pixels[40,50]=127
        self.http.body=PGM_HEADER+pixels.tobytes()
        self.wait_for(lambda:"并非纯二值" in self.stream.latest(-1)[2])
        self.assertIsNone(self.stream.latest(-1)[1])
        self.http.body=PGM_HEADER+self.frame.tobytes()
        self.wait_for(lambda:self.stream.latest(-1)[1] is not None)
        np.testing.assert_array_equal(self.stream.latest(-1)[1],self.frame)
    def test_truncated_and_oversized_payloads_are_rejected(self):
        self.http.body=PGM_HEADER+b"\0"*5
        self.stream.start(self.url)
        self.wait_for(lambda:"尺寸/格式" in self.stream.latest(-1)[2])
        self.http.body=PGM_HEADER+self.frame.tobytes()+b"extra"*200
        self.wait_for(lambda:"长度异常" in self.stream.latest(-1)[2])
        self.assertIsNone(self.stream.latest(-1)[1])
    def test_real_cpp_http_to_qt_exact_pixels(self):
        executable=os.environ.get("BINARY_HTTP_TEST_SERVER")
        if not executable:
            self.skipTest("requires built native HTTP test server")
        process=subprocess.Popen([executable,"--serve"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE,text=True)
        try:
            self.assertIn("READY",(line.strip() for line in iter(process.stdout.readline,"")))
            self.stream.start("http://127.0.0.1:18982/binary.pgm")
            self.wait_for(lambda:self.stream.latest(0)[1] is not None)
            yy,xx=np.indices((120,160))
            expected=np.where((xx+yy)%3,255,0).astype(np.uint8)
            np.testing.assert_array_equal(self.stream.latest(0)[1],expected)
        finally:
            self.stream.stop()
            output,error=process.communicate("stop\n",timeout=3)
            self.assertEqual(process.returncode,0,error)

    def test_button_uses_ip_and_no_local_analysis_or_extra_image_stream(self):
        board=FakeVisionBoard()
        with patch("app.QSettings") as settings:
            settings.return_value.value.return_value=None
            host=VisionHost()
        host.board_debug_dialog.debug_port=board.server.serverPort()
        host.url_edit.setText(f"http://127.0.0.1:{self.http.server_port}/stream")
        host.show()
        try:
            with patch("app.analyze") as analyze:
                host.binary_button.click()
                self.wait_for(lambda:host.current_frame is not None)
                np.testing.assert_array_equal(host.current_frame,self.frame)
                analyze.assert_not_called()
                self.assertIsNone(host.current_result)
                host.on_raw_hover(40,40)
                self.assertIn("(40, 40) = 255",host.pixel_label.text())
                host.on_raw_hover(0,0)
                self.assertIn("(0, 0) = 0",host.pixel_label.text())
                self.assertIs(host.stream,host.binary_stream)
                self.assertEqual(host.workspace_tabs.currentIndex(),1)
                self.assertIn("板端原始二值图",host.view_boxes["raw"].title())
                self.assertFalse(host.board_debug_dialog._image_enabled)
                self.assertTrue(all(path=="/binary.pgm" for path in self.http.paths))
                self.assertTrue(all(line=="GET" for line in board.commands))
                with tempfile.TemporaryDirectory() as directory:
                    path=str(Path(directory)/"binary.png")
                    with patch("app.QFileDialog.getSaveFileName",return_value=(path,"")):
                        host.save_raw_frame()
                    np.testing.assert_array_equal(cv2.imread(path,cv2.IMREAD_GRAYSCALE),self.frame)
                host.disconnect_stream()
                count=len(self.http.paths);QTest.qWait(150)
                self.assertEqual(len(self.http.paths),count)
        finally:host.close();board.close();QTest.qWait(10)
