# 软件分类与代码入口

本目录是软件导航。2026-10-27 将本车 `user_app` 按功能分类，同一模块的
`.hpp` 和 `.cpp` 放在一起；构建入口仍为 `Loongson_2K300_301_LIB/main`。
本次只调整文件位置、构建和测试引用，不修改算法、参数、通信协议或动力门控。

| 模块 | 目录/文件 | 职责 |
|---|---|---|
| 板端应用 | [user_app](../Loongson_2K300_301_LIB/user_app/) | 本车视觉、调试通信、遥控等 |
| 程序入口 | [main.cpp](../Loongson_2K300_301_LIB/main/main.cpp) | 选择并启动应用 |
| 车辆运行 | [runtime/](../Loongson_2K300_301_LIB/user_app/runtime/) | `cruise`：组织视觉、5 ms 控制和网络线程 |
| 视觉算法 | [vision/](../Loongson_2K300_301_LIB/user_app/vision/) | 像素读取、边界、几何、中线、前瞻、十字和圆环 |
| 控制计算 | [control/](../Loongson_2K300_301_LIB/user_app/control/) | `cruise_control`、`cruise_settings`：闭环、门控和参数持久化 |
| 本车硬件访问 | [hardware/](../Loongson_2K300_301_LIB/user_app/hardware/) | `gyro`、`mpu6050`、`motor_output`；区别于根目录硬件设计资料 |
| 硬件参数入口 | [board_config.hpp](../Loongson_2K300_301_LIB/user_app/hardware/board_config.hpp) | IO、PWM、方向、设备路径、采集规格和机械换算参数统一在此修改 |
| 通信与调参 | [communication/](../Loongson_2K300_301_LIB/user_app/communication/) | `teleop`、`vision_debug_server`：遥控、参数和遥测 |
| 系统状态 | [system/](../Loongson_2K300_301_LIB/user_app/system/) | `board_system_monitor`：整板 CPU 和内存采样 |
| 视觉 | [vision.cpp](../Loongson_2K300_301_LIB/user_app/vision/vision.cpp) | 采集、预处理、扫线和调试图 |
| 视觉结果 | [vision_result.cpp](../Loongson_2K300_301_LIB/user_app/vision/vision_result.cpp) | 前瞻位置、偏差与有效性 |
| 元素候选 | [vision_elements.cpp](../Loongson_2K300_301_LIB/user_app/vision/vision_elements.cpp) | 初步候选判断、参数检查 |
| 板端调参 | [vision_debug_server.cpp](../Loongson_2K300_301_LIB/user_app/communication/vision_debug_server.cpp) | 接收参数、发送状态数值 |
| Linux 上位机 | [Tools_host_linux](../Tools_host_linux/README.md) | 图像预览、板端调参和遥控界面 |
| 板端模块测试 | [user_app/tests](../Loongson_2K300_301_LIB/user_app/tests/) | 按 `runtime/vision/control/hardware/communication/system` 对应分类 |
| 上位机测试 | [Tools_host_linux/tests](../Tools_host_linux/tests/) | Python 测试 |
| 库与系统驱动 | [libraries](../Loongson_2K300_301_LIB/libraries/)、[driver](../Loongson_2K300_301_LIB/driver/) | 龙邱接口与 Linux 驱动 |
| 厂商例程/工具 | [example](../Loongson_2K300_301_LIB/example/)、[Tools_host](../Tools_host/) | 上游示例及工具 |

文件归属按主要职责划分。`vision.cpp` 仍包含采集和图传的运行组织，`teleop.cpp`
仍保留手动遥控运行入口；本轮不拆分它们的函数。`vision_binary_capture` 随视觉归档，
因为它同时承载正式二值化和采集数据序列化。

硬件接线、设备节点、方向极性、频率、摄像头采集规格和机械尺寸统一维护在
`hardware/board_config.hpp`，各模块直接引用，后续同类参数也加入这里。
修改后需要重新编译并部署。摄像头分辨率仍受现有视觉坐标、标定和协议约束；
动力启动仍要求明确确认陀螺仪方向。PID、目标速度和视觉阈值继续使用原有调参入口。

VS Code 最近使用的 `Loongson_2K300_301_LIB` 工作区已配置 Bookmarks 书签
“硬件参数入口”；在侧边栏 Bookmarks 中可直接打开。书签和开关保存在该工作区
的 `.vscode/`，沿用本机编辑器配置的忽略规则。

## 当前正式视觉链路

`vision.cpp::stream_gray_http` → 二值化 → 起点和双边界 → 同行实测中点 →
`AdaptiveLookahead::select`（160×120 原图第 45～55 行）→ 十字/单边/相遇核验 →
`GuidancePredictor::update` → `VisionResult` → 控制线程。

圆环相关代码及测试保留，但当前实时入口不调用圆环状态机。画出中线、找到前瞻点、
视觉有效和控制器允许输出是不同条件；`DIRECTION_ONLY` 没有前瞻交点，仍按预测处理。

## 构建与环境

- 板端构建入口在 `Loongson_2K300_301_LIB/main/build.sh`，交叉编译器及依赖由
  该目录下 `scripts/` 管理。运行前阅读脚本，确认本机路径与依赖。
- `main/toolchain_path.cmake` 是上游已跟踪文件，当前含本机绝对路径；换电脑时需要调整，
  本次不改变构建逻辑。
- Linux 上位机安装和启动见其 README；运行测试不等于板端视觉或电机验收。
- 按用户要求，压缩包和解压后的工具链、依赖库均入库，详见 [工具链说明](toolchain.md)。
  工程 `build/` 与 Python 缓存继续忽略；编译器运行时自带的 `.o` 文件属于工具链，必须保留。
  上游历史中的内核和驱动二进制保留，不重写历史。
- 板端调参通过现有保存协议写配置文件，不修改源码；应用参数与保存参数的区别见上位机手册。
