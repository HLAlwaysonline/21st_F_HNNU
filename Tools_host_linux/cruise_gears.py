"""板端档位的界面与协议；只保存设定，不计算或启动控制。"""
import time

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QLabel, QPushButton


class CruiseGears:
    def __init__(self, panel):
        self.panel = panel
        self.supported = False
        self.revision = 0
        self.selected = 1
        self.matches = False
        self.flags = [False] * 5
        self.values = None
        self.extra = [600, 0, 600, 0, 2000, 4000, 0, 0, 300, 0, 100, 2000, 600]
        self.pending = ""
        self.deadline = self.query_at = 0.0
        self._header = None
        self.cached = {}  # 电脑保存已读取/标定过的完整档位，板端文件为权威来源。
        self.save_button = QPushButton("保存当前控制参数到此档")
        self.add_button = QPushButton("新增档位")
        self.label = QLabel("连接支持档位的新版板端后可标定；默认5档均待标定。")
        self.label.setWordWrap(True)
        self.save_button.clicked.connect(lambda: self.request("save"))
        self.add_button.clicked.connect(lambda: self.request("add"))
        panel.gear_combo.activated.connect(lambda _index: self.request("select"))
        panel.gear_combo.setToolTip("选择已标定档位会恢复该档全部控制参数；待标定档保留当前参数。点击保存才覆盖此档，启动无需先保存。")

    def reset(self):
        self.panel._cruise_after_sync = False
        self.supported = False
        self.revision = 0
        self.pending = ""
        self.deadline = 0.0
        self._header = None

    def capture(self):
        p = self.panel
        extra = list(self.extra)
        extra[:3] = [p.power_spin.value(), int(p.cruise_pressure_check.isChecked()),
                     round(p.cruise_pressure_duty_spin.value() * 100)]
        if p.speed_test_dialog is not None:
            extra[3:7] = p.speed_test_dialog.values()
        if p.yaw_test_dialog is not None:
            extra[7:12] = p.yaw_test_dialog.values()
        extra[12] = round(p.esc_test_dialog.duty_spin.value() * 100)
        return (*p._tuning_values(), *extra)

    def valid_values(self, values):
        lower = [0, 0, 500, 0, 0, 0, 0, -36000, 0, 0, 1, 100, 500]
        upper = [5000, 1, 1000, 7000, 100000, 100000, 10000, 36000, 15000, 50000, 2000, 72000, 1000]
        return (isinstance(values, (list, tuple)) and len(values) == 26
                and all(type(v) is int for v in values) and self.panel._valid_tuning(values[:13])
                and all(lo <= value <= hi for value, lo, hi in zip(values[13:], lower, upper))
                and bool(values[17] or values[18]))

    def load_cache(self, saved):
        cached = saved.get("gears", {})
        selected = saved.get("selected_gear", 1)
        if not isinstance(cached, dict) or type(selected) is not int or not 1 <= selected <= 64:
            return
        self.cached = {key: values for key, values in cached.items() if self.valid_values(values)}
        values = self.cached.get(str(selected))
        if values is not None:
            self.selected = selected
            self.extra = list(values[13:])
            self.values = tuple(values)
            with QSignalBlocker(self.panel.cruise_pressure_duty_spin):
                self.panel.cruise_pressure_duty_spin.setValue(self.extra[2] / 100)
            with QSignalBlocker(self.panel.cruise_pressure_check):
                self.panel.cruise_pressure_check.setChecked(bool(self.extra[1]))
            with QSignalBlocker(self.panel.esc_test_dialog.duty_spin):
                self.panel.esc_test_dialog.duty_spin.setValue(self.extra[12] / 100)
            count = saved.get("gear_count", max(5, selected))
            if type(count) is int and 5 <= count <= 64 and selected <= count:
                with QSignalBlocker(self.panel.gear_combo):
                    self.panel.gear_combo.clear()
                    self.panel.gear_combo.addItems([f"{i} 档" + ("（电脑缓存）" if str(i) in self.cached else "（待核对）")
                                                   for i in range(1, count + 1)])
                    self.panel.gear_combo.setCurrentIndex(selected - 1)
            self.label.setText("已恢复电脑档位缓存；连接后以板端回读核对。")

    def restore_dialog(self, kind):
        p = self.panel
        if kind == "speed":
            widgets = [p.speed_test_dialog.target_spin, *p.speed_test_dialog.pid_spins]
            values, scales = self.extra[3:7], [1000, 1, 1, 1]
        else:
            d = p.yaw_test_dialog
            widgets = [d.target_spin, d.kp_spin, d.kd_spin, d.angle_kp_spin, d.rate_limit_spin]
            values, scales = self.extra[7:12], [100, 100, 1000, 100, 100]
        for widget, value, scale in zip(widgets, values, scales):
            with QSignalBlocker(widget):
                widget.setValue(value / scale if scale != 1 else value)

    def apply(self, values):
        p = self.panel
        p._set_tuning_values(values[:13])
        self.extra = list(values[13:])
        for widget, value in ((p.power_spin, self.extra[0]),
                              (p.cruise_pressure_duty_spin, self.extra[2] / 100),
                              (p.esc_test_dialog.duty_spin, self.extra[12] / 100)):
            with QSignalBlocker(widget):
                widget.setValue(value)
        with QSignalBlocker(p.cruise_pressure_check):
            p.cruise_pressure_check.setChecked(bool(self.extra[1]))
        p._test_target_mps = self.extra[3] / 1000
        if p.speed_test_dialog is not None:
            self.restore_dialog("speed")
        if p.yaw_test_dialog is not None:
            self.restore_dialog("angle")
        p._board_tuning = tuple(values[:13])
        p._tuning_known = True
        p._tuning_dirty = p._save_failed = False
        p._tuning_inflight = None
        p._tuning_deadline = 0.0
        p._draft_board = p._endpoint()
        p.tuning_label.setText("已读回板端控制设定；核心参数修改后自动同步，启动巡航无需先保存档位。")

    def editable(self):
        p = self.panel
        return (self.supported and self.revision and p._ready and p._board_mode == 0
                and not (p._armed or p._arming or p._disarming or p._esc_enabled or p._esc_deadline
                         or p._cruise_after_sync or self.pending or p._tuning_inflight is not None))

    def is_saved(self):
        return self.matches and self.values is not None and self.capture() == self.values

    def refresh(self):
        enabled = bool(self.editable())
        self.panel.gear_combo.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
        self.add_button.setEnabled(enabled)
        if self.pending and self.pending != "get":
            p = self.panel
            for widget in (*p._tuning_spins, p.power_spin, p.cruise_pressure_check, p.cruise_pressure_duty_spin,
                           p.speed_test_button, p.yaw_test_button):
                widget.setEnabled(False)
            if self.pending != "update" and not p._cruise_after_sync:
                p.cruise_start_button.setEnabled(False)
            for dialog in (p.speed_test_dialog, p.yaw_test_dialog):
                if dialog is not None:
                    for widget in dialog.findChildren(type(p.turn_kp_spin)):
                        widget.setEnabled(False)
                    for widget in dialog.findChildren(type(p.power_spin)):
                        widget.setEnabled(False)
                    dialog.apply_button.setEnabled(False)
            p.esc_test_dialog.duty_spin.setEnabled(False)

    def request(self, kind):
        if not self.editable():
            return
        p = self.panel
        p.save_timer.stop()
        selected = p.gear_combo.currentIndex() + 1
        if kind == "save":
            command = f"GEAR_SAVE {selected} {self.revision} " + " ".join(map(str, self.capture()))
        elif kind == "select":
            command = f"GEAR_SELECT {selected} {self.revision}"
        else:
            command = f"GEAR_ADD {self.revision}"
        if p._write(command + "\n"):
            self.pending = kind
            self.deadline = time.monotonic() + 5
            self.label.setText("正在同步档位，等待板端保存确认…")
        p._refresh_controls()

    def update_tuning(self, values):
        if not self.revision or self.pending:
            return False
        command = f"SET_TUNING_REV {self.revision} " + " ".join(map(str, values)) + "\n"
        if not self.panel._write(command):
            return False
        self.pending = "update"
        self.deadline = time.monotonic() + 5
        return True

    def poll(self, now):
        if not (self.supported and self.panel._ready):
            return
        if self.deadline and now > self.deadline:
            self.panel._drop_connection("档位同步超时，保存结果未知；重连后读取板端核对")
        elif not self.pending and now - self.query_at >= 1:
            if self.panel._write("GET_GEARS\n"):
                self.pending = "get"
                self.query_at = now
                self.deadline = now + 5

    def receive(self, line):
        p = self.panel
        if line.startswith("GEAR_ERROR "):
            error = line.split(maxsplit=1)[1]
            self.pending = "error"
            p._cruise_after_sync = False
            p._tuning_deadline = 0.0
            p._tuning_inflight = None
            p._save_failed = True
            self.label.setText({"changed": "另一端已修改参数；本次未覆盖。请核对草稿后重新同步或保存。",
                                "busy": "请先停车并关闭负压，再保存或选档。",
                                "persist": "板端持久保存未确认，未切换运行参数；请核对后重试。"}.get(error, "档位操作失败：" + error))
            return
        parts = line.split()
        try:
            if parts[0] == "GEARS":
                revision, selected, matches, count = map(int, parts[2:6])
                flags = list(map(int, parts[6:]))
                if (parts[1] != "2" or revision < 1 or not 5 <= count <= 64 or len(flags) != count
                        or not 1 <= selected <= count or matches not in (0, 1) or any(v not in (0, 1) for v in flags)):
                    raise ValueError("档位列表非法")
                self._header = (revision, selected, bool(matches), flags)
                return
            revision = int(parts[2])
            values = tuple(map(int, parts[3:]))
            if (parts[0] != "GEAR_VALUES" or parts[1] != "2" or not self.valid_values(values)
                    or not self._header or revision != self._header[0]):
                raise ValueError("档位参数非法")
        except (ValueError, IndexError):
            p._drop_connection("板端档位版本或参数错误；请配套更新板端main和上位机")
            return
        previous_revision = self.revision
        previous_values = self.values
        previous_selected, previous_flags = self.selected, self.flags
        operation = self.pending
        conflict = (previous_revision and revision != previous_revision and values != self.values and operation == "get"
                    and (p._tuning_dirty or self.values is not None and self.capture() != self.values))
        self.revision, self.selected, self.matches, self.flags = self._header
        self._header = None
        self.pending = ""
        self.deadline = 0.0
        self.query_at = time.monotonic()
        self.values = values
        if operation == "update":
            p._receive_tuning("TUNING_SAVED 2 " + " ".join(map(str, values[:13])))
        elif not previous_revision and p._tuning_dirty and p._draft_board == p._endpoint():
            p._board_tuning = values[:13]
            p._tuning_known = True
            p._tuning_deadline = 0.0
            self.extra = list(values[13:])
        elif (operation == "save" or operation == "select" and self.flags[self.selected - 1]
              or not previous_revision or (revision != previous_revision and not conflict
                  and operation not in ("error", "add", "select") and values != previous_values)):
            self.apply(values)
        if conflict:
            p.save_timer.stop()
            p._save_failed = True
            p._board_tuning = values[:13]
            p._tuning_dirty = p._tuning_values() != values[:13]
            p._cruise_after_sync = False
            self.label.setText("车机已修改参数；电脑草稿保留。请核对后重新同步或保存。")
        elif operation != "error" and not (p._save_failed and operation == "get"):
            self.label.setText(f"当前 {self.selected} 档 · " + ("参数已恢复或保存，电脑与板端已确认" if self.is_saved() else
                "待标定，保留当前参数；不影响巡航启动" if not self.flags[self.selected - 1] else "当前修改尚未存入此档；不影响巡航启动"))
        if self.matches:
            self.cached[str(self.selected)] = list(values)
        if not previous_revision or previous_selected != self.selected or previous_flags != self.flags or operation in ("save", "select", "add", "error"):
            with QSignalBlocker(p.gear_combo):
                p.gear_combo.clear()
                p.gear_combo.addItems([f"{i + 1} 档" + ("（已标定）" if ready else "（待标定）")
                                       for i, ready in enumerate(self.flags)])
                p.gear_combo.setCurrentIndex(self.selected - 1)
        # 只备份实际变化；每秒只读轮询不能变成每秒磁盘同步，避免卡住界面心跳。
        if revision != previous_revision or operation in ("save", "select"):
            if not p._cache_tuning():
                self.label.setText("板端已确认，但电脑备份保存失败；请检查电脑保存目录。")
        p._refresh_controls()
        p._schedule_tuning_save()
