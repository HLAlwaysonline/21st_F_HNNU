"""Bottom teleop panel focus and stop behavior against a loopback fake board."""

import os
import sys
import time
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import VisionHost
from Tools_host_linux.tests.test_teleop_panel import FakeBoard


class TeleopDockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def setUp(self):
        self.cruise_storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.cruise_storage.cleanup)
        self.cruise_path_patch = patch("teleop_panel.DEFAULT_CONFIG_PATH", Path(self.cruise_storage.name)/"cruise.json")
        self.cruise_path_patch.start()
        self.addCleanup(self.cruise_path_patch.stop)
        self.board = FakeBoard()
        self.settings = patch("app.QSettings")
        self.settings.start().return_value.value.return_value = None
        self.host = VisionHost()
        self.dock = self.host.teleop_dock
        self.panel = self.host.teleop_panel
        self.panel._can_drive = lambda: True
        self.host.url_edit.setText("127.0.0.1")
        self.host.show()
        self.host.activateWindow()
        self.host.show_teleop()
        self.panel.port_spin.setValue(self.board.server.serverPort())
        self.panel.setFocus()
        QTest.qWait(20)

    def tearDown(self):
        self.host.close()
        self.host.deleteLater()
        self.board.close()
        self.settings.stop()
        QTest.qWait(10)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 1
        while not predicate() and time.monotonic() < deadline:
            QTest.qWait(5)
        self.assertTrue(predicate(), self.panel.status_label.text())

    def drive(self):
        self.panel.connect_button.click()
        self.wait_for(lambda: self.panel._ready)
        self.assertFalse(self.board.drives())  # IP connection alone cannot move the car.
        self.panel.arm_button.click()
        self.wait_for(lambda: self.panel._armed)
        self.assertIn("ARM", self.board.lines)
        QTest.keyPress(self.panel, Qt.Key_W)
        self.wait_for(lambda: self.board.drives() and self.board.drives()[-1][1:] == (600, 600))

    def test_dock_below_preview_and_release_and_hide_stop(self):
        self.assertFalse(self.dock.isWindow())
        self.assertIs(self.dock.window(), self.host)
        self.assertGreaterEqual(self.dock.y(), self.host.workspace_tabs.geometry().bottom())
        self.assertIs(QApplication.activeWindow(), self.host)
        self.assertFalse(hasattr(self.panel, "code_edit"))
        self.drive()
        QTest.keyRelease(self.panel, Qt.Key_W)
        self.wait_for(lambda: self.board.drives()[-1][1:] == (0, 0))
        QTest.keyPress(self.panel, Qt.Key_W)
        self.wait_for(lambda: self.board.drives()[-1][1:] == (600, 600))
        self.dock.close_button.click()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        self.assertFalse(self.dock.isVisible())
        self.host.show_teleop()
        self.assertFalse(self.panel._armed)

    def test_editing_board_parameters_stops_motion(self):
        self.drive()
        self.host.board_debug_dialog.bottom.setFocus()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        self.assertFalse(self.panel._armed)

    def test_tab_switch_stops_and_dock_stays_below_new_preview(self):
        self.drive()
        self.host.workspace_tabs.setCurrentIndex(1)
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertFalse(self.dock.isVisible())
        self.host.show_teleop()
        self.host.resize(1000, 650)
        QTest.qWait(20)
        self.assertTrue(self.host.centralWidget().rect().contains(self.dock.geometry()))
        self.assertGreaterEqual(self.dock.y(), self.host.workspace_tabs.geometry().bottom())
        self.assertFalse(self.panel._armed)

    def test_minimizing_main_window_stops_motion(self):
        self.drive()
        self.host.showMinimized()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))


if __name__ == "__main__":
    unittest.main()
