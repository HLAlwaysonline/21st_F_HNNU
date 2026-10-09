import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capture_stream import CaptureStream, parse_live_source


class CaptureStreamTests(unittest.TestCase):
    def test_source_types(self):
        self.assertEqual(parse_live_source("http://car.local:8080/stream"),
                         ("mjpeg", "http://car.local:8080/stream"))
        self.assertEqual(parse_live_source("rtsp://camera.local/live"),
                         ("capture", "rtsp://camera.local/live"))
        self.assertEqual(parse_live_source("http://camera.local/live.m3u8"),
                         ("capture", "http://camera.local/live.m3u8"))
        self.assertEqual(parse_live_source("/dev/video0"), ("capture", "/dev/video0"))
        self.assertEqual(
            parse_live_source("/dev/v4l/by-id/usb-example-camera-video-index0"),
            ("capture", "/dev/v4l/by-id/usb-example-camera-video-index0"),
        )
        self.assertEqual(parse_live_source("0"), ("capture", 0))
        with self.assertRaises(ValueError):
            parse_live_source("not-an-address")

    def test_reads_frames_through_video_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "source.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"),
                                     20, (64, 48))
            self.assertTrue(writer.isOpened())
            for value in range(12):
                writer.write(np.full((48, 64, 3), 40 + value * 10, dtype=np.uint8))
            writer.release()

            stream = CaptureStream()
            try:
                stream.start(path)
                deadline = time.monotonic() + 3
                frame = None
                while time.monotonic() < deadline:
                    _, frame, _ = stream.latest(0)
                    if frame is not None:
                        break
                    time.sleep(0.01)
                self.assertIsNotNone(frame)
                self.assertEqual(frame.shape, (48, 64, 3))
            finally:
                stream.stop()


if __name__ == "__main__":
    unittest.main()
