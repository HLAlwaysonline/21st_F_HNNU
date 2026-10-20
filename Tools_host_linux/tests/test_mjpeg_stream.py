import sys
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
import socket

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjpeg_stream import MjpegStream


class MjpegStreamTests(unittest.TestCase):
    def test_stop_closes_stalled_body_and_header_connections(self):
        for send_headers in (False, True):
            with self.subTest(send_headers=send_headers):
                entered, released, disconnected = Event(), Event(), Event()

                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, *_args):
                        pass

                    def do_GET(self):
                        if send_headers:
                            self.send_response(200)
                            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                            self.end_headers()
                            self.wfile.flush()
                        entered.set()
                        self.connection.settimeout(1)
                        try:
                            if self.connection.recv(1) == b"":
                                disconnected.set()
                        except socket.timeout:
                            pass
                        released.wait(1)

                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                Thread(target=server.serve_forever, daemon=True).start()
                stream = MjpegStream()
                try:
                    stream.start(f"http://127.0.0.1:{server.server_port}/stream")
                    self.assertTrue(entered.wait(1))
                    worker = stream._thread
                    stream.stop()
                    self.assertTrue(disconnected.wait(0.5))
                    self.assertFalse(worker.is_alive())
                    self.assertEqual(stream.latest(0)[2], "未连接")
                finally:
                    stream.stop()
                    released.set()
                    server.shutdown()
                    server.server_close()

    def test_receives_board_style_mjpeg(self):
        image = np.full((20, 30, 3), 180, dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        jpeg = encoded.tobytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for _ in range(30):
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode()
                            + b"\r\n\r\n" + jpeg + b"\r\n"
                        )
                        self.wfile.flush()
                        time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        serving = Thread(target=server.serve_forever, daemon=True)
        serving.start()
        stream = MjpegStream()
        try:
            stream.start(f"http://127.0.0.1:{server.server_port}/stream")
            deadline = time.monotonic() + 2
            data = None
            while time.monotonic() < deadline:
                _, data, _ = stream.latest(0)
                if data is not None:
                    break
                time.sleep(0.01)
            self.assertEqual(data, jpeg)
        finally:
            stream.stop()
            server.shutdown()
            server.server_close()

    def test_reconnects_after_stream_ends(self):
        image = np.full((12, 16, 3), 140, dtype=np.uint8)
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                requests.append(1)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        stream = MjpegStream()
        try:
            stream.start(f"http://127.0.0.1:{server.server_port}/stream")
            deadline = time.monotonic() + 4
            sequence = 0
            while time.monotonic() < deadline:
                sequence, _, _ = stream.latest(0)
                if sequence >= 2:
                    break
                time.sleep(0.02)
            self.assertGreaterEqual(len(requests), 2)
            self.assertGreaterEqual(sequence, 2)
        finally:
            stream.stop()
            server.shutdown()
            server.server_close()

    def test_stop_does_not_wait_for_stalled_server(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                time.sleep(2)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        stream = MjpegStream()
        try:
            stream.start(f"http://127.0.0.1:{server.server_port}/stream")
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if stream.latest(0)[2] == "已连接，等待画面":
                    break
                time.sleep(0.01)
            start = time.monotonic()
            stream.stop()
            self.assertLess(time.monotonic() - start, 0.5)
        finally:
            stream.stop()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
