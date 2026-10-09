# 工具链与依赖库

按用户要求，仓库保存完整 `Loongson_2K300_301_LIB/tools/`，可以在克隆后使用现成的
工具链和依赖，无需再次从网盘下载。根目录源码和硬件导航路径保持原样。

| 位置（相对 tools/） | 内容 |
|---|---|
| `loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6/` | x86_64 Linux 主机使用的 LoongArch 交叉编译器及 sysroot |
| `loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.6.tar.xz` | 上游工具链原始压缩包 |
| `LQ_Dep_libs/opencv_install/` | OpenCV 安装目录 |
| `LQ_Dep_libs/ncnn_install/` | ncnn 安装目录 |
| `LQ_Dep_libs/apriltag_install/` | AprilTag 安装目录 |
| `LQ_Dep_libs/ffmpeg_install/` | FFmpeg 安装目录 |
| `LQ_Dep_libs/*_install.tar.xz` | 对应依赖的上游原始压缩包 |

`tools/` 准备时约 446 MiB，包含二进制和符号链接。推荐用 Git 克隆以保留链接和
可执行权限；工具链内的运行时 `.o` 文件不是本工程产生的临时文件。

## 换电脑后的检查

1. 确认使用 x86_64 Linux 主机；这是交叉编译器的主机平台，不是开发板架构。
2. 根据克隆位置修改 `main/toolchain_path.cmake` 的绝对路径，或按现有构建脚本设置路径。
3. 检查依赖的 `.pc` 文件、`PKG_CONFIG_PATH` 和库路径是否指向当前目录。现有安装目录中
   可能包含安装时的绝对路径，完整上传不等于已完成跨电脑重定位。
4. 按板端构建入口编译，再在板上验证；不要把成功上传当成编译或板端运行通过。

压缩包与解压目录均保留。今后升级工具链时更新相应版本说明，并明确压缩包是否仍对应
解压目录；本次未重新编译或重新打包厂商工具链。
