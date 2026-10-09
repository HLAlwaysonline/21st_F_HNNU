# 软件分类与代码入口

本目录是软件导航。为保留现有构建、部署和编辑器路径，源码本次不搬迁。

| 模块 | 目录/文件 | 职责 |
|---|---|---|
| 板端应用 | [user_app](../Loongson_2K300_301_LIB/user_app/) | 本车视觉、调试通信、遥控等 |
| 程序入口 | [main.cpp](../Loongson_2K300_301_LIB/main/main.cpp) | 选择并启动应用 |
| 视觉 | [vision.cpp](../Loongson_2K300_301_LIB/user_app/src/vision.cpp) | 采集、预处理、扫线和调试图 |
| 视觉结果 | [vision_result.cpp](../Loongson_2K300_301_LIB/user_app/src/vision_result.cpp) | 前瞻位置、偏差与有效性 |
| 元素候选 | [vision_elements.cpp](../Loongson_2K300_301_LIB/user_app/src/vision_elements.cpp) | 初步候选判断、参数检查 |
| 板端调参 | [vision_debug_server.cpp](../Loongson_2K300_301_LIB/user_app/src/vision_debug_server.cpp) | 接收参数、发送状态数值 |
| Linux 上位机 | [Tools_host_linux](../Tools_host_linux/README.md) | 图像预览、板端调参和遥控界面 |
| 板端模块测试 | [user_app/tests](../Loongson_2K300_301_LIB/user_app/tests/) | C++ 测试源文件 |
| 上位机测试 | [Tools_host_linux/tests](../Tools_host_linux/tests/) | Python 测试 |
| 库与系统驱动 | [libraries](../Loongson_2K300_301_LIB/libraries/)、[driver](../Loongson_2K300_301_LIB/driver/) | 龙邱接口与 Linux 驱动 |
| 厂商例程/工具 | [example](../Loongson_2K300_301_LIB/example/)、[Tools_host](../Tools_host/) | 上游示例及工具 |

## 构建与环境

- 板端构建入口在 `Loongson_2K300_301_LIB/main/build.sh`，交叉编译器及依赖由
  该目录下 `scripts/` 管理。运行前阅读脚本，确认本机路径与依赖。
- `main/toolchain_path.cmake` 是上游已跟踪文件，当前含本机绝对路径；换电脑时需要调整，
  本次不改变构建逻辑。
- Linux 上位机安装和启动见其 README；运行测试不等于板端视觉或电机验收。
- 按用户要求，压缩包和解压后的工具链、依赖库均入库，详见 [工具链说明](toolchain.md)。
  工程 `build/` 与 Python 缓存继续忽略；编译器运行时自带的 `.o` 文件属于工具链，必须保留。
  上游历史中的内核和驱动二进制保留，不重写历史。
- 调参服务当前修改运行内存，不等于修改源码或已实现断电保存。
