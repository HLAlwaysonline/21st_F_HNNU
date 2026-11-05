"""Portable paths and imports, without accessing a board or a camera."""
import builtins
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import host_paths


class WindowsCompatibilityTests(unittest.TestCase):
    def test_windows_paths_belong_to_current_user(self):
        with patch("host_paths.sys.platform", "win32"), patch.dict("os.environ", {"LOCALAPPDATA": "C:/Users/test/AppData/Local"}):
            self.assertEqual(host_paths.data_directory("vision-host", "cruise_params.json"),
                Path("C:/Users/test/AppData/Local/2K301VisionHost/vision-host/cruise_params.json"))
            self.assertEqual(host_paths.recording_directory(), Path.home() / "Videos/2K301VisionHost")

    def test_linux_keeps_existing_paths(self):
        with patch("host_paths.sys.platform", "linux"):
            self.assertEqual(host_paths.data_directory(), Path("/home/hl/05_AI/01_codex/03_Data"))
            self.assertEqual(host_paths.recording_directory(), Path("/home/hl/图片/智能车/视频录像"))

    def test_camera_module_imports_without_fcntl(self):
        original = builtins.__import__
        def import_without_fcntl(name, *args, **kwargs):
            if name == "fcntl":
                raise ImportError("Windows")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=import_without_fcntl):
            module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "camera_controls.py"))
        with self.assertRaisesRegex(OSError, "Windows"):
            module["CameraControls"]("/dev/video0")


if __name__ == "__main__":
    unittest.main()
