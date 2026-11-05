# 2K301 视觉调试上位机 · Windows 64 位免安装版

## 启动

1. 将整个 ZIP 解压到本机可写目录。
2. 双击 `2K301VisionHost.exe`。不需要安装 Python 或运行 pip。
3. 保留同目录 `_internal` 文件夹，不能只复制 exe。
4. 电脑与板子连接同一路由器，填写板子当前 IP，点击“连接板端”。
   图片8080、板端扫线8081、诊断8091、遥控8090沿用原协议。

面向 Windows 10（1809及以后）/11 x64；不包含32位或Windows ARM64原生版本。
Windows版使用独立固定的Qt 6.8.3运行库，避免依赖新版Qt的系统ICU接口；Linux依赖不变。
程序未作商业代码签名；若系统显示发布者未知，应先核对随附SHA256校验文件。
只打开一个上位机连接同一块板子，避免多个诊断窗口互相挤掉连接。

## 功能

保留板端实时扫线、原始二值图、参数保存/回读、档位加载与保存、遥控、巡航、
速度环/角度保持测试、CPU/内存、摄像头帧率、环岛和绕障实时调试，以及图片/录像查看和录制。
控制和识别仍在板端执行，PC不参与底盘闭环计算。
板端服务需已运行；此包不会上传程序、修改板子或自动启动车辆。

按确认范围，Windows包不提供本机离线C++绕障重算，该选项卡已禁用。
Linux V4L2硬件曝光设置不适用于Windows本机USB摄像头；请使用厂商工具。
板端摄像头帧率调参不受此限制。

选已标定档位恢复其非视觉参数；修改后可不存档直接启动，板端确认参数后才生效。
新电脑不附带旧电脑的IP、已调档位或电机使能状态，连接后读取板端实际设定。
保持原有显式启用和急停规则，第一次换电脑联调请架空车轮确认方向与停车。

## 文件位置

- 参数/档位电脑备份、环岛/绕障设置：`%LOCALAPPDATA%\2K301VisionHost\` 下对应模块。
- 启动与错误日志：`%LOCALAPPDATA%\2K301VisionHost\logs\app.log`。
- 普通录像默认：`%USERPROFILE%\Videos\2K301VisionHost\`，保存时可另选目录。
- 绕障录像及其JSONL记录：保存对话框中选定的文件位置，默认位于模块数据目录。

详细功能说明见`source\使用手册.md`。旧手册中的Linux绝对路径以此处Windows路径为准。

## 从源码重新打包

在Windows x64安装Python 3.13后，用终端执行：

```powershell
python -m pip install -r requirements-windows.txt pyinstaller==6.22.3
python build_windows.py --output C:\2K301Build
```

结果位于`C:\2K301Build\dist\2K301VisionHost`。发行包不包含Python安装器或构建工具，
它已经带有运行时依赖；`source`为可编辑上位机源码，`licenses`为依赖许可。
