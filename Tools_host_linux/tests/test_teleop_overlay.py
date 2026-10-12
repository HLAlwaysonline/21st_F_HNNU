"""Embedded teleop focus and stop behavior against a loopback fake board."""

import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import VisionHost
from Tools_host_linux.tests.test_teleop_panel import FakeBoard


class TeleopOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def setUp(self):
        self.board = FakeBoard()
        self.settings = patch("app.QSettings")
        self.settings.start().return_value.value.return_value = None
        self.host = VisionHost()
        self.overlay = self.host.teleop_overlay
        self.panel = self.host.teleop_panel
        self.panel._can_drive = lambda: True
        self.host.url_edit.setText("127.0.0.1")
        self.host.show()
        self.host.activateWindow()
        self.host.show_teleop()
        self.panel.port_spin.setValue(self.board.server.serverPort())
        self.panel.code_edit.setText("1234abcd")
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
        self.panel.arm_button.click()
        self.wait_for(lambda: self.panel._armed)
        QTest.keyPress(self.panel, Qt.Key_W)
        self.wait_for(lambda: self.board.drives() and self.board.drives()[-1][1:] == (600, 600))

    def test_overlay_has_no_window_and_release_and_close_stop(self):
        self.assertFalse(self.overlay.isWindow())
        self.assertIs(self.overlay.window(), self.host)
        self.assertIs(self.overlay.parentWidget(), self.host.board_debug_dialog.image_surface)
        self.assertIs(QApplication.activeWindow(), self.host)
        self.drive()
        QTest.keyRelease(self.panel, Qt.Key_W)
        self.wait_for(lambda: self.board.drives()[-1][1:] == (0, 0))
        QTest.keyPress(self.panel, Qt.Key_W)
        self.wait_for(lambda: self.board.drives()[-1][1:] == (600, 600))
        self.overlay.close_button.click()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        self.assertFalse(self.overlay.isVisible())
        self.host.show_teleop()
        self.assertFalse(self.panel._armed)

    def test_editing_board_parameters_stops_motion(self):
        self.drive()
        self.host.board_debug_dialog.bottom.setFocus()
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))
        self.assertFalse(self.panel._armed)

    def test_tab_switch_stops_and_overlay_fits_other_preview(self):
        self.drive()
        self.host.workspace_tabs.setCurrentIndex(1)
        self.wait_for(lambda: "DISARM" in self.board.lines)
        self.assertFalse(self.overlay.isVisible())
        self.host.show_teleop()
        self.assertIs(self.overlay.parentWidget(), self.host.local_image_surface)
        self.host.resize(1000, 650)
        QTest.qWait(20)
        self.assertTrue(self.overlay.parentWidget().rect().contains(self.overlay.geometry()))
        self.assertFalse(self.panel._armed)

    def test_drag_title_stops_and_stays_inside_image(self):
        self.drive()
        QTest.mousePress(self.overlay.title, Qt.LeftButton, pos=QPoint(10, 10))
        self.wait_for(lambda: "DISARM" in self.board.lines)
        QTest.mouseMove(self.overlay.title, QPoint(40, 20))
        QTest.mouseRelease(self.overlay.title, Qt.LeftButton, pos=QPoint(40, 20))
        self.assertTrue(self.overlay.parentWidget().rect().contains(self.overlay.geometry()))
        self.assertEqual(self.board.drives()[-1][1:], (0, 0))


if __name__ == "__main__":
    unittest.main()
