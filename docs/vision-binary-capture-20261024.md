# 纯二值输入采集（仅电脑保存）

用于重新采集十字多角度丢线姿态，不是十字识别修复或90%验收结果。
默认运行方式不变；仅显式 `--binary-export 帧数` 进入本模式。

## 操作

1. 在原上位机先保存当前视觉参数到电脑和板端，然后停车、结束旧main，确认没有其他
   动力进程。导出不会替另一个进程停车，不用落地动力巡航采集。
2. 按原有方法更新板端main。本轮已构建的程序在电脑：
   `/home/hl/05_AI/01_codex/03_Data/binary-export-20261024-aCXbvx/loongarch-build/main`。
   **不是工程内旧的 `main/build/main`。** 本轮没有上传或启动板端程序。
3. 在电脑终端执行（不是板端终端）：

   ```bash
   python3 "/home/hl/Share/CarCode/开源代码/理工开源/2K301/Tools_host_linux/capture_binary.py" 192.168.3.104 --frames 2700
   ```

   默认执行板端 `/root/main --binary-export 2700`；路径不同时加
   `--main /板端绝对路径/main`。需要电脑已有可信的板端SSH主机记录；不跳过主机密钥
   校验，也不自动改写known_hosts。支持终端交互输入SSH密码，首次等待最多60秒，
   数据中断最多10秒。主机密钥未信任、变化或认证失败时先处理SSH，不会回退动力模式。
4. 出现“只读采集，不启动电机/遥控/HTTP”后，手动推动车体，包含进入十字、下角离场、
   出口恢复，并覆盖原来丢线的不同角度。2700帧只有实际90FPS时才约30秒；不保证
   摄像头或无线链路达到90FPS。不启动上位机录像，不把屏幕录制当作本样本。
5. 电脑提示“采集完成”才算完整。把所显示目录内的 **frames.bin 与 frames.csv 一起提供**。
   Ctrl+C、断网、短帧、超时、写盘错误或SSH非零退出均报“未完成”，不要当完整录像验收。

## 数据与边界

- 唯一输出目录：`/home/hl/05_AI/01_codex/03_Data/binary-capture-日期时间-随机后缀/`。
  不覆盖旧文件，板端不保存采集文件。
- `frames.bin`：无文件头，按帧拼接；每帧160×120、19200字节、行优先、仅0或255。
  没有文字、彩线、缩放、底栏或JPEG重编码；2700帧为51,840,000字节。
- `frames.csv`：前两行以`#`开头，原样保留协议与CONFIG元数据；随后是
  `seq,timestamp_ns,threshold_used`。序号1开始，时间戳为板端取得灰度帧后的单调时钟，
  **不是摄像头硬件曝光时间戳**。CONFIG保存阈值方式、起扫、最小宽、位移、前瞻行距等。
  前瞻仍是现有`lookahead`行距；绝对目标y为`119-bottom_skip-lookahead`，0表示未设置。
- 采集和正式视觉共用`threshold_frame`，都在灰度旋转180°后阈值化。本模式不做扫线，
  保存的是将交给扫线的二值输入，便于之后离线运行完整正式链路。
- 只读加载main同目录已保存的`vision_params.conf`，**不能沿用另一进程只应用但未保存的
  表单值**。未成功加载时沿用现有默认值，CSV与启动日志记录实际值。
- 本进程不初始化电机、编码器或IMU，不启动8090/8091/HTTP服务，不增加工作线程。
  发送遇背压采用非阻塞短写和单帧2秒总期限，失败立即结束，不堆积帧队列。
  SDK及信号日志转至stderr，与独立数据FD隔离。
- 接收端核验尺寸、帧序、正且递增的时间戳、0/255、END、EOF和SSH退出码；完整帧
  验证后才写出。写盘失败尝试回滚本帧；若磁盘故障也使回滚失败，仍报失败，必须重新
  检查文件长度与CSV，不能声称所有故障情况下前缀都完整。
- 90FPS的原始像素负载为1.728MB/s，不含SSH开销；实际采样速率由CSV时间戳计算。
  本轮没有板端CPU、摄像头协商、无线或实车性能测量。

## 复用与验证

先核对GitHub现有采集方案：[v4l-utils](https://github.com/gjasny/v4l-utils)与
[libauto原始图像接口](https://github.com/AutoAutoAI/libauto)。本任务必须取得本工程阈值
之后的像素，不是单纯另开设备录像，故保留龙邱取图与OpenCV阈值，仅用系统SSH和Python
标准库传输/保存，没有下载、安装或移植新框架。已有MJPEG接口继续保留，但不充当逐像素
无损二值输入。参考理工`camera.cpp::get_mmap_image(1)`及`start.cpp`取图→line_init→
find_edge_line调用；不照搬参考硬件、标定或阈值实现。

本机通过：C++发送/阈值ASan+UBSan检查，13组既有视觉ASan+UBSan回归，21项电脑接收
检查，真实main分支加无硬件桩19例，以及真实C++两帧发送→Python接收的字节核验。
LoongArch main交叉构建通过。命令行分支桩不等于实际SDK/相机/SSH验收。

最小复测入口：`user_app/tests/vision/vision_binary_capture_test.cpp`（需OpenCV、pthread）；
电脑协议检查：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s Tools_host_linux/tests -p test_capture_binary.py -v
```

测试/构建证据位于`03_Data/binary-export-20261024-aCXbvx`。尚未部署、采集实际新样本或
启动车轮；十字全录像有效率至少90%的目标仍未通过，后续按真实二值全帧重放验收，
不丢弃困难帧，也不通过放宽分叉、穿黑、历史身份或500ms保护凑比例。
