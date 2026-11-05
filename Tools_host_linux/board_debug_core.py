"""Standalone offline C++ bypass replay; no board connection or control commands."""
from __future__ import annotations
import ctypes as C
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import cv2
import numpy as np
from host_paths import data_directory

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Loongson_2K300_301_LIB/user_app"
DATA = data_directory("目标板绕行_20261101", "190819")
LIBRARY = DATA / "libboard_debug.so"
SOURCES = [Path(__file__).with_name("board_debug_native.cpp")] + [
    APP / "vision" / (name + ".cpp") for name in
    ("vision_board_debug", "vision_board", "vision_border", "vision_pixel")]
# Names/order mirror the explicit C ABI; UI values are replay-only.
PARAMETERS = (("near_y", "开始绕行：底座下沿行号", 25, 86, 65),
              ("side_pixels", "侧面通过：底座离图像中轴", 5, 50, 20),
              ("side_y", "侧面通过：底座下沿行号", 26, 87, 84),
              ("lost_ms", "近端离场后等待（毫秒）", 120, 1000, 220),
              ("recover_ms", "道路居中确认（毫秒）", 200, 3000, 600))
STAGES = ("0 搜索并确认底座", "1 接近目标板", "2 向指定侧绕出", "3 沿障碍侧面通过",
          "4 回正 / 等待道路居中", "5 视觉恢复完成", "待检查：证据不足，需重置")
REASONS = {
    "SEARCH_BASE": "未发现底座", "CONFIRMING_BASE": "正在确认连续观测", "BASE_CONFIRMED": "底座已稳定确认",
    "WAIT_NEAR_BASE": "等待底座接近", "NEAR_BASE_START_TURN": "底座已到开始绕行行号",
    "WAIT_OPPOSITE_SIDE_AND_NEAR": "等待底座位于绕行反侧且到近端", "BASE_OPPOSITE_NEAR": "底座已移至绕行反侧近端",
    "WAIT_MEASURED_NEAR_EDGE_EXIT": "等待同一底座触及近端边缘", "CLIPPED_CURRENT_EDGE_CANDIDATE": "本帧有相交的近端裁切候选（橙框）",
    "VISUAL_EDGE_EXIT_ONLY": "已有连续近端裁切证据，底座已离开89行以内的有效区", "WAIT_CENTERED_ROAD": "等待道路重新居中并保持",
    "VISUAL_RECOVERY_ONLY": "仅视觉恢复完成；整车净空与里程尚未验证",
    "BASE_LOST_BEFORE_TURN": "开始绕行前丢失底座", "BASE_LOST_BEFORE_SIDE": "尚无侧面通过证据便丢失底座",
    "LOST_WITHOUT_EDGE_EVIDENCE": "没有连续近端裁切证据，不能因漏检判定离场",
    "BASE_REAPPEARED": "回正期间重新发现底座",
    "TARGET_CHANGED": "目标编号发生变化", "FRAME_TIME_GAP": "帧时间倒退、重复或间隔超过250毫秒",
    "AMBIGUOUS_EDGE_CANDIDATES": "近端有竞争候选，不能把关联失败当作底座离场",
    "ROAD_LOST": "当前道路丢失", "CLIPPED_TRACK_TIMEOUT": "裁切目标持续停留，不能用超时判断已经通过",
    "LOST_WITHOUT_EXIT_TAIL": "尚未看到底座缩至近端末梢便丢失，不能判定离场",
    "BAD_INPUT": "图像、方向或参数无效", "NOT_BINARY": "输入不是二值像素",
    "DIRECTION_CHANGED_RESET_REQUIRED": "中途改向，需从头重置",
}

def build_engine():
    DATA.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(["pkg-config", "--cflags", "--libs", "opencv4"], capture_output=True, text=True)
    if probe.returncode == 0:
        deps = shlex.split(probe.stdout)
    else:
        native = DATA.parents[1] / "vision-cross-20261017-jKqEVq/native/root/usr"
        if not (native / "include/opencv4").is_dir():
            raise RuntimeError("缺少电脑端OpenCV开发库；请查看构建日志。")
        libdir = native / "lib/x86_64-linux-gnu"
        deps = ["-I" + str(native / "include/opencv4"), "-L" + str(libdir),
                "-Wl,--disable-new-dtags,-rpath," + str(libdir), "-lopencv_imgproc", "-lopencv_core"]
    temporary = DATA / "libboard_debug.build.so"
    command = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-Wl,-z,defs"]
    command += ["-I" + str(APP / name) for name in ("vision", "hardware", "control")]
    result = subprocess.run(command + [str(p) for p in SOURCES] + deps + ["-o", str(temporary)],
                            capture_output=True, text=True, env=dict(os.environ, TMPDIR=str(DATA)))
    (DATA / "board-build.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("C++绕障引擎构建失败：\n" + result.stderr[-2500:])
    temporary.replace(LIBRARY)

def camera_binary(frame):
    # This project's unadorned recordings: 160x120 camera + optional 122-row telemetry footer.
    if frame is None or frame.shape[:2] not in ((120,160), (242,160)):
        raise ValueError("仅支持160×120原图或本项目160×242原始录像，不能使用带扫线的录像。")
    gray = cv2.cvtColor(frame[:120], cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame[:120]
    if np.any((gray > 32) & (gray < 223)):
        raise ValueError("需要未叠加的二值原图录像；当前包含灰度/叠加像素。")
    binary = np.where(gray >= 128, 255, 0).astype(np.uint8)
    binary[:25] = 0; binary[93:] = 0
    return binary

class BoardEngine:
    def __init__(self):
        self.handle = None
        if not LIBRARY.is_file():
            raise RuntimeError("请先点击“构建绕障引擎”。")
        headers = list((APP / "vision").glob("*.hpp")) + list((APP / "hardware").glob("*.hpp"))
        if any(p.stat().st_mtime > LIBRARY.stat().st_mtime for p in SOURCES + headers):
            raise RuntimeError("源码已更新，请构建绕障引擎后重启上位机。")
        self.lib = C.CDLL(str(LIBRARY))
        self.lib.bd_create.restype = C.c_void_p
        self.lib.bd_destroy.argtypes = self.lib.bd_reset.argtypes = [C.c_void_p]
        self.lib.bd_configure.argtypes = [C.c_void_p] + [C.c_int] * 6
        self.lib.bd_frame.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_uint64,
                                     C.c_void_p,C.c_int,C.c_char_p,C.c_int]
        self.handle = self.lib.bd_create()
        if not self.handle:
            raise RuntimeError("C++绕障引擎初始化失败")

    def close(self):
        if self.handle:
            self.lib.bd_destroy(self.handle); self.handle = None

    def __del__(self):
        self.close()

    def reset(self):
        self.lib.bd_reset(self.handle)

    def configure(self, right=False, **values):
        expected = {p[0] for p in PARAMETERS}
        if set(values) != expected or type(right) is not bool or any(type(values[k]) is not int or not low <= values[k] <= high
                for k, _, low, high, _ in PARAMETERS):
            raise ValueError("绕障参数字段或范围无效")
        if not self.lib.bd_configure(self.handle, int(right), *[values[p[0]] for p in PARAMETERS]):
            raise ValueError("开始绕行行号必须小于侧面通过行号")

    def process(self, binary, timestamp_ms):
        if binary.shape != (120,160) or binary.dtype != np.uint8 or np.any((binary != 0) & (binary != 255)):
            raise ValueError("仅接受160×120二值图像")
        if type(timestamp_ms) is not int or not 0 <= timestamp_ms <= 2**64-1:
            raise ValueError("帧时间无效")
        binary = np.ascontiguousarray(binary)
        overlay = np.empty((120,160,3), np.uint8); info = C.create_string_buffer(4096)
        if not self.lib.bd_frame(self.handle,binary.ctypes.data,binary.nbytes,timestamp_ms,
                                overlay.ctypes.data,overlay.nbytes,info,len(info)):
            raise RuntimeError("C++绕障计算失败")
        return overlay, json.loads(info.value)

if __name__ == "__main__":
    if sys.argv[1:] != ["--build"]:
        raise SystemExit("用法：board_debug_core.py --build")
    build_engine()
    print("绕障调试引擎构建完成：", LIBRARY)
