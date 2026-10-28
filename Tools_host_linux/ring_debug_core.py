"""Offline replay C++ engine and parameter labels; live RingDebugDialog never runs this engine."""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Loongson_2K300_301_LIB/user_app"
DATA = Path("/home/hl/05_AI/01_codex/03_Data/vision-host-ring")
LIBRARY = DATA / "libring_debug.so"
PARAMETER_FILE = DATA / "params.json"
SOURCES = [Path(__file__).with_name("ring_debug_native.cpp")] + [
    APP / "vision" / (name + ".cpp") for name in (
        "vision_ring_patch", "vision_ring_guidance", "vision_ring_debug", "vision_border", "vision_pixel",
        "vision_path", "vision_geometry", "vision_result", "vision_elements",
        "vision_guidance", "vision_cross", "vision_lookahead",
    )
] + [APP / "control/cruise_control.cpp"]
STAGES = ("普通道路 / 等待入口", "首次发现环岛", "初步入环", "第一次到出口",
          "准备入环", "环内行驶", "出弯过渡", "第二次到出口 / 出环")
# key, caption, upper bound. Defaults are read directly from C++, never duplicated here.
PARAMETERS = {
    1: (("a_drop", "A点边界突变量（像素）", 80),
        ("p_prominence", "P点突出量（像素）", 80),
        ("island_width", "封闭黑岛最小宽度（像素）", 120),
        ("outer_tolerance", "外侧直线允许误差（像素，阶段2共用）", 40),
        ("p_exit_margin", "P距有效下沿≤此值时转阶段2（像素）", 30),
        ("p_track_step", "同一P每帧允许追踪位移（像素）", 80)),
    2: (("entry_move", "内V向下移动量（像素）", 80),),
    3: (("first_exit_move", "外V向下移动量（像素）", 80),),
    4: (("turn_move", "外V近移量（像素）", 80),
        ("turn_near", "外V距起扫行最大距离（像素）", 90),
        ("turn_frame", "外侧起点靠画框距离（像素）", 80),
        ("turn_recover", "外侧起点离开画框距离（像素）", 80),
        ("turn_inner", "内边界距起扫行最大距离（像素）", 90),
        ("turn_arc_mm", "中线前瞻弧长（毫米）", 1000)),
    5: (("inside_move", "外V向下移动量（像素）", 80),),
    6: (("exit_near", "断裂点距起扫行最大距离（像素）", 90),
        ("exit_recover", "外侧起点离开画框距离（像素）", 80),
        ("outlet_support", "左上出口白区支持边长（像素）", 30),
        ("exit_arc_mm", "补线中线前瞻弧长（毫米）", 1000)),
    7: (("leave_clear_ms", "内V消失持续时间（毫秒）", 5000),
        ("leave_reach", "双边恢复最小向上长度（像素）", 90)),
}
for _stage in PARAMETERS:
    PARAMETERS[_stage] = ((f"confirm_{_stage}", "转段确认时间（毫秒）" if _stage != 1
                          else "入口及转段确认时间（毫秒）", 2000),) + PARAMETERS[_stage]
LIMITS = {key: maximum for rows in PARAMETERS.values() for key, _, maximum in rows}
MINIMUMS = {"p_exit_margin": 3}  # P点形状核验需要上下各3行支持。


def build_engine() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    # Prefer installed development libraries; reuse the existing local native runtime otherwise.
    probe = subprocess.run(["pkg-config", "--cflags", "--libs", "opencv4"], capture_output=True, text=True)
    if probe.returncode == 0:
        import shlex
        deps = shlex.split(probe.stdout)
    else:
        native = DATA.parent / "vision-cross-20261017-jKqEVq/native/root/usr"
        if not (native / "include/opencv4").is_dir():
            raise RuntimeError("找不到电脑端OpenCV开发库；没有自动下载或安装。")
        libdir = native / "lib/x86_64-linux-gnu"
        deps = ["-I" + str(native / "include/opencv4"), "-L" + str(libdir),
                "-Wl,--disable-new-dtags,-rpath," + str(libdir), "-lopencv_imgproc", "-lopencv_core"]
    temporary = DATA / "libring_debug.build.so"
    command = ["g++", "-std=c++14", "-O2", "-fPIC", "-shared", "-pthread", "-Wl,-z,defs"]
    command += ["-I" + str(APP / name) for name in ("vision", "control", "hardware", "runtime", "communication", "system")]
    command += [str(p) for p in SOURCES] + deps + ["-o", str(temporary)]
    result = subprocess.run(command, capture_output=True, text=True, env=dict(os.environ, TMPDIR=str(DATA)))
    (DATA / "build.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("C++调试引擎构建失败：\n" + result.stderr[-2500:])
    temporary.replace(LIBRARY)


class RingEngine:
    def __init__(self):
        self.handle = None
        if not LIBRARY.is_file():
            raise RuntimeError("请先点击“构建调试引擎”。")
        dependencies = SOURCES + [p for name in ("vision", "control", "hardware", "runtime", "communication", "system")
                                  for p in (APP / name).glob("*.hpp")]
        if any(p.stat().st_mtime > LIBRARY.stat().st_mtime for p in dependencies):
            raise RuntimeError("C++源码已更新，请构建调试引擎后重启上位机。")
        self.lib = C.CDLL(str(LIBRARY))
        self.lib.rd_create.restype = C.c_void_p
        self.lib.rd_destroy.argtypes = [C.c_void_p]
        self.lib.rd_get.argtypes = [C.c_void_p, C.c_char_p]
        self.lib.rd_set.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        self.lib.rd_scan.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        self.lib.rd_reset.argtypes = [C.c_void_p]
        self.lib.rd_frame.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_uint64,
                                     C.c_void_p, C.c_int, C.c_char_p, C.c_int]
        self.handle = self.lib.rd_create()
        if not self.handle:
            raise RuntimeError("C++调试引擎初始化失败")

    def close(self):
        if self.handle:
            self.lib.rd_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def values(self):
        return {key: self.lib.rd_get(self.handle, key.encode()) for key in LIMITS}

    def configure(self, values, scan=(27, 6, 18)):
        if set(values) != set(LIMITS) or any(type(v) is not int or not MINIMUMS.get(k,1) <= v <= LIMITS[k] for k, v in values.items()):
            raise ValueError("环岛参数字段或范围不正确")
        if len(scan) != 3 or any(type(v) is not int for v in scan) or not (0 <= scan[0] <= 64 and 1 <= scan[1] <= 160 and 1 <= scan[2] <= 160):
            raise ValueError("基础扫线参数不正确")
        for key, value in values.items():
            if not self.lib.rd_set(self.handle, key.encode(), value):
                raise ValueError("参数被C++引擎拒绝：" + key)
        if not self.lib.rd_scan(self.handle, *scan):
            raise ValueError("基础扫线参数被拒绝")
        self.reset()

    def reset(self):
        self.lib.rd_reset(self.handle)

    def process(self, binary, timestamp_ms):
        if binary.shape != (120, 160) or binary.dtype != np.uint8 or np.any((binary != 0) & (binary != 255)):
            raise ValueError("仅接受板端160×120无损二值像素")
        binary = np.ascontiguousarray(binary)
        output = np.empty((120, 160, 3), dtype=np.uint8)
        text = C.create_string_buffer(4096)
        if not self.lib.rd_frame(self.handle, binary.ctypes.data, binary.nbytes, timestamp_ms,
                                 output.ctypes.data, output.nbytes, text, len(text)):
            raise RuntimeError("C++环岛计算失败")
        return output, json.loads(text.value)


if __name__ == "__main__":
    if sys.argv[1:] != ["--build"]:
        raise SystemExit("用法：ring_debug_core.py --build")
    build_engine()
    print("调试引擎构建完成：", LIBRARY)
