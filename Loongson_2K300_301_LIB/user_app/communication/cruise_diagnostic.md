# 无线串口巡航故障采集

用于定位“负压预转后巡航停止”，不修改编码器/IMU死区、PID、停车条件或自动恢复行为。
普通运行不设置 `LQ_DIAG_UART` 即不启动观察线程；正常巡航与环岛协议保持原样。

## 本次连接与使用

板端 BLE6A20 为 `/dev/ttyS1`，115200，8N1；硬件入口为 `hardware/board_config.hpp`。
电脑为 `/dev/serial/by-id/usb-SEEKFREE_BLE6A20_D70575506C54-if00`。
先确认停车并结束占用 UART 的终端；板端临时停止 `serial-getty@ttyS1.service`，不 disable。
电脑先运行接收器，再启动板端应用（每次应用重启使用新的接收目录，seq 会从头开始）：

```bash
# Ubuntu电脑；只接收，不发送字节，不控制小车
python3 Tools_host_linux/receive_cruise_diagnostic.py \
  --output /home/hl/05_AI/01_codex/03_Data/串口故障诊断_20261103/新一轮 \
  --seconds 1800
```

```bash
# 板端；必须先结束原main，禁止两个main同时访问硬件
systemctl stop serial-getty@ttyS1.service
cd /home/root
LQ_DIAG_UART=/dev/ttyS1 ./main --cruise-check -1
# 上一进程退出后，正式试验改用下面一行；仅进入待启动状态，由用户手动启动巡航
LQ_DIAG_UART=/dev/ttyS1 ./main --cruise -1
```

先架起驱动轮确认停车输出为0，再由用户手动启动。观察线程没有收命令功能。
不要在出现故障后立即重启；保留 `uart.raw`、`samples.jsonl` 和上位机停车提示。
结束诊断后，停车、退出 main/接收器并释放 UART，然后恢复板端无线登录：
`systemctl start serial-getty@ttyS1.service`。重启后原 enabled 配置仍会启用登录，诊断前需再次临时停止。

## 记录含义与限制

每个5ms控制周期只复制采样；独立线程约100ms发送一次最新状态N，故障F和其前一拍B另行保留。
串口非阻塞且没有无界队列，每种故障保留第一个未发送事件，整批写入内核缓冲完成后清槽。
持续同一状态不重复触发；恢复再故障或运行模式变化可再次记录。同类故障在拥堵期间会合并，
这不是完整200Hz历史；发送成功也不等于无线接收端确认，实际原始接收文件才是接收证据。

`DIAG1` CSV各列以串口HEADER和电脑脚本FIELDS为准：

- `seq/sample_ns`：当前进程控制序号/该拍开始的板端单调时钟；`tx_ns`是组包时刻。电脑时间不能与板端时间直接相减。
- `status`：0就绪、1配置、2方向、3视觉、4IMU、5编码器、6周期、7视觉缓降、8设备I/O异常。
- `read_mask`：位1为本拍IMU新样本、位2左轮、位4右轮、位8控制步进完成。未到达的阶段不能将默认0解释为测量0。
- `imu_result`：-1未调用、0新样本、1尚无新样本、2读取错误。`imu_ns`用于区分旧IMU缓存；I/O异常另含error。
- `left/right_period`：和SDK轮速完全同一次MMIO读取的原始周期寄存器；SDK旧接口仍保留，未加入再次读取或滤波。
- `left/right_sdk`及`left/right_mps`：原SDK值和原机械换算后的轮速。现有异常条件是非有限数或任一轮绝对速度严格大于7m/s，未改变。
- `gyro_raw/z_dps`：Z原始采样和扣零偏后的传感器轴角速度；尚未乘车辆安装方向符号。
- `vision_ns/frame/vision_valid/deviation`：本拍采用的视觉输入；视觉画面正常不等于编码器/IMU/周期有效。
- `period_ok/period_us/imu_read_us/encoder_us/step_us`：原周期门限结果、拍间隔和分段时间，单位微秒。
- `mode_before/after`：0停车、1手动、2巡航、3速度测试、4角度测试。`*_calculated_pwm`是控制计算值；`*_output_pwm`是实际提交驱动的门控后指令，不是示波器测量。

起机、未启用行驶时也可能记录视觉未就绪/周期超限，须结合mode及上位机时间判断是否就是本次停车。
控制线程因I/O异常退出后观察线程不重发同一seq；接收器last_age增长意味着没有新记录，不能继续使用旧值。

## 验证边界

本机ASan/UBSan检查真实Controller编码器越界、前一拍与故障锁存、发送确认后重录、旧确认不清除新事件、
PTY实际收包和串口写满时采样仍继续；电脑解析器使用实际PTY数据校验。原巡航/环岛相关9组检查和
完整LoongArch构建通过。板端静止无动力检查接收2387条，所有提交的左右PWM均为0。
这些验证不证明实车故障已解决；真实启动/行驶故障需读取本次无线记录后判断。

## 本轮实测（2026-11-03）

用户手动启动成功后，约4秒内捕获seq19250：mode 2→0，imu_result=2，
read_mask=0，error为“I²C 读取失败：Input/output error”，IMU调用耗时9845us。
本拍尚未进入编码器读取，默认0不能解释为实测轮速。前一拍seq19249两轮1.415/1.301m/s、
原始周期9822/10682，周期5003us；状态VisionGrace（短时丢线缓降），尚在运行。
板端内核在启动后2403.162626秒记录i2c-5 sendbytes: NAK bailout，与本拍2403.160968533秒开始一致。
现有runtime在IMU Error后抛异常，catch调用fail(control_io)并退出worker；图像线程继续。
本轮直接停车原因确定为IMU I²C事务失败，不代表已排除历史上的编码器或周期故障，
也不能仅凭NAK认定干扰、供电、线束或芯片损坏。未修改停车策略、未自动重新使能动力。

## 2026-11-04：短暂读错容错与手动恢复

用户授权先放宽软件失效限制。IMU样本年龄、采样/控制周期检查统一由
`cruise::kControlSampleTimeoutNs`限定为50ms（原20ms）。runtime不再因一次IMU Error抛异常；
每5ms目标周期下一拍继续读取，过期按最后成功读取时间判断，不刷新旧样本时刻。
超过50ms仍无有效数据则原控制会话停车并继续采样；新数据恢复不会自动输出，用户可手动重新ARM。
保留其他未预期硬件异常的fatal处理、NaN/未来时间拒绝、原编码器7m/s、视觉500ms和手动300ms心跳保护。
未加入死区、未修改PID、引脚、I²C时序或传感器初始化/零偏校准。

串口现在也锁存可恢复的IMU读错：imu_result=2、error有原始错误，read_mask缺少位1；
status保留该拍真实控制结果（容错期可为0，过期为4/6），不把读错伪装成控制线程退出。
电脑JSON新增派生event_name=imu_read_error，旧status_name仍表示控制结果。
一般设备异常status=8仍保留其含义。终端增加IMU读错累计/连续计数。

新增无硬件回归：旧版在30ms缺采处失败；新版50ms内继续，51ms缺采停车，拒绝带故障ARM，
恢复有效新采样后仍保持0PWM，手动ARM后可用同一会话恢复；周期超过50ms及NaN仍停车。
部署新main需要先退出旧进程并启动新版本一次；之后这种IMU失效恢复不再要求重启进程。
板子当前未开机，本次没有上传、改设备树或实车试跑；架起驱动轮后先以低速验证停止与手动恢复。
