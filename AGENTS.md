# 项目开发与讲解约定

## 版本管理与分类（2026-10-09）

- 以本目录为 Git 根目录；个人 GitHub 远程为 `origin`，龙邱官方来源为 `upstream`。
- 按 [版本管理约定](docs/version-control.md) 检查、提交和同步。用户要求实施修改时，
  按功能建立小提交并记录验证状态；纯解释、审查请求不自动修改或提交代码。
- 不提交凭据、工程构建产物和缓存；按用户 2026-10-09 的明确要求，完整跟踪
  `Loongson_2K300_301_LIB/tools/` 中的工具链、依赖库及压缩包，含编译器运行时所需的
  `.o` 文件。个人开发分支使用 `main`；不强推、不擅自丢弃未提交改动。
- 硬件入口为 `hardware/README.md`，软件入口为 `software/README.md`；
  本次保留现有源码路径，硬件设计文件按硬件目录约定归档。
- 只有核对远程后才能宣称已上传；认证或权限失败时保留本地提交并明确告知用户。

本项目目标是：在龙邱 2K301 平台上，使用 C++、龙邱库和 OpenCV，模块化实现赛道视觉。`ZouMaGuanBei`/理工开源工程用于参考算法思路和对照行为，硬件接口以当前龙邱库为准。

## 当前协作方式（用户于2026-09-30调整）

1. 采用模块式开发和讲解，替代此前零基础逐行手写的教学方式。默认不再拆解基础 C++ 语法，不要求用户重写已有库功能；用户询问具体语法时再解释。
2. 按模块讲清目标、输入输出、数据流、关键接口、参数选择和验收标准。推进单位是一个有完整功能且可验证的模块，不再限制为几行代码。
3. 通用功能优先直接调用龙邱库和 OpenCV，包括采集、格式转换、阈值、Otsu、灰度统计、滤波、几何变换、绘图和保存。图像默认以 cv::Mat 在视觉模块内部传递，不强制经过自定义 GrayImage 或逐像素复制。
4. 赛道特有的边界选择、跟踪策略、丢线处理、中线构造和偏差计算仍需设计。根据任务选择库函数或自定义逻辑，不把库函数当成完整赛道识别方案。
5. 用户要求梳理思路时，给出清晰模块方案；要求提供代码时，给完整且范围明确的模块示例；只有明确要求直接修改工程时才代写源码。既有练习代码在实施迁移前保留。
6. 编译通过、板端运行通过、视觉效果验证通过分别报告，不混为一谈。性能结论依据分阶段实测，不根据一次FPS差异推断原因。

## 理工视觉思路定期对照（用户于2026-10-13要求）

1. 开始一个视觉模块前、完成该模块并推进下一模块前，必须阅读本地理工开源对应实现及实际调用位置，核对本工程的处理流程、输入输出和坐标含义。
2. 间隔一段时间后恢复视觉开发、切换任务或上下文恢复时，以及更换扫线算法、几何坐标系、中线构造或前瞻方法时，必须重新对照，不能只依赖此前的总结。
3. 对照范围包括：采集/二值化、畸变校正与逆透视、起点、左右独立边界跟踪、丢线判定、滤波与重采样、单侧中线构造、前瞻与结果选择。区分“目标相同”和“算法一致”，不能把简化版宣称为完整复现。
4. 记录本次核对过的参考文件/函数、当前实现、差异原因和下一步对齐行动，更新 [视觉对照记录](docs/vision-reference-alignment.md)，并向用户说明重要偏差。
5. 通用功能可使用龙邱库和 OpenCV替代参考工程实现；摄像头标定参数、逆透视矩阵、道路尺度和控制量需要按当前硬件与坐标系确定，不能直接照搬参考数值。
6. 如采用教学简化、调试保护或不同处理顺序，明确其适用阶段、验证方式与后续迁移步骤；发现流程偏离既定理工路线时先指出并修正推进计划，不在未说明的情况下继续扩展另一套方案。

## 代码语言边界

1. 使用 C++，保持 `.hpp/.cpp` 分离。优先简单函数、结构体和必要的类，不引入无需求支撑的复杂框架。
2. 优先由标准库和 OpenCV 管理内存。cv::Mat 的普通赋值通常共享像素数据；缓存、跨线程传递和异步处理时明确所有权和有效期，按需 clone，不声称传递 Mat 一定没有复制或生命周期风险。
3. 已写的 GrayImage、手写阈值和小图测试作为学习成果保留，后续正式视觉链路允许直接使用 cv::Mat 和 OpenCV 替代。

## 项目实施约束

1. 硬件平台固定为龙邱 2K301，驱动调用以本仓库龙邱库的真实接口为准，不把理工开源中针对 2K0300/ZF 库的调用照搬过来。
2. `main.cpp` 只负责选择并启动应用；车辆运行、视觉和控制逻辑必须放在 `user_app` 中的独立模块，不堆进 `main.cpp`。
3. 按模块推进，讲清模块协作关系；遵守上面的当前协作方式，不自动恢复旧的逐行教学要求。
4. 视觉开发期间默认禁止电机输出，先用保存图像、屏幕预览或日志验证算法。进入实车电机测试前，必须提醒架起驱动轮、设置 PWM 为 0 的失效保护，并明确本步风险。
5. 每次修改都只触及当前步骤必需的最少文件，保留一个最小可运行检查，不提前搭建复杂框架。

## 当前模块开发路线

1. 图像输入与预处理：龙邱库取灰度帧，以 cv::Mat 传递，OpenCV 阈值/Otsu，保存灰度图与二值图并验证效果。
2. 赛道识别：选择感兴趣区域，定位起点，提取与跟踪左右边界，处理丢线，输出有效性和调试叠加图。
3. 几何与路径：按实测需要加入标定、畸变校正、逆透视、平滑和重采样，构造中线与前瞻偏差。逆透视可以作用于图像或提取后的点，顺序按方案确定，不宣称必须先逆透视再扫线。
4. 输出与运行：统一视觉结果接口，携带偏差、有效性、时间戳和必要的质量信息，供后续控制模块使用。先静态验证，再单独安排电机联调。
5. 基础循迹稳定后逐项加入圆环、坡道、斑马线和标志牌等功能。

# 龙芯赛道
硬件：
1.目前使用核心板龙邱2k301
2.使用f车模三轮，采用两轮驱动，前面是万向轮，通过两轮差速转向
     马达的齿轮比和车轮的齿轮比是1：4.25,也就是马达转4.25圈，车轮转一圈
     编码器的与车轮的齿轮比是1；2.26,也就是编码器转2.26圈，车轮转一圈
     轮胎的直径为64mm
3,电机的pwm是10000Hz，一般我们用个4000就行了，也就是占空比为40%
4.编码器
| 功能 | 当前配置 |
|龙邱的方向编码器1024线|
| 左轮脉冲 | ENC PWM0 / GPIO64 |
| 左轮方向 | GPIO72 |
| 右轮脉冲 | ENC PWM1 / GPIO65 |
| 右轮方向 | GPIO73 |
| 前进符号校正 | 左轮 -1.0，右轮 +1.0

5.电机驱动配置
| 左电机 PWM | ATIM CH1 / GPIO81 |
| 左电机方向 | GPIO21，前进电平为低 |
| 右电机 PWM | ATIM CH2 / GPIO82 |
| 右电机方向 | GPIO22，前进电平为高 |
| PWM 频率 | 10 kHz |
| 软件输出上限 | HMI `PWM MAX` 可在 0～7000 内调整，默认 1600、软件硬上限 7000；最终值待负责人实车标定 |
| 目标速度软件上限 | 7.0 m/s；仅为配置允许范围，实际安全车速待实车标定 |
| 普通寻迹速度 | 速度单位为 m/s；当前默认基础速度约 0.712 m/s，由上层规划按偏差与置信度降速，仍需实车标定 |

左右轮采用差速转向；`steering > 0` 表示右转，此时左轮为外轮。速度环为增量式 PID，所有速度量均为 m/s；。

6.摄像头是uvc免驱动的，接口USB2.0,130度视角，商品页标称 160×120、320×240、640×360 和 640×480 最高 180 FPS；实际 MJPEG 枚举
7。车模双驱动马达配置，RS380马达，额定电压7.2V，空载电流小于630mA，最大功率大于20W，空载转速：15000正负3000rpm
8.电池是11.4V 30c 1500ma锂电池

#### 4.7.3 按键、拨码和显示接口

| 母板资源 | GPIO | 芯片主功能 | 资源分配 |
|---|---:|---|---|
| 按键0 | 44 | UART2_TX | 按键输入 |
| 按键1 | 45 | UART2_RX | 按键输入 |
| 按键2 | 80 | I2S_D0 | 按键输入 |
| 拨码开关1 | 17 | LCD_D13 | 拨码输入 |
| 拨码开关2 | 20 | LCD_D16 | 拨码输入 |
| 屏幕 D/C | 48 | I2C0_SCL | 屏幕控制 |
| 屏幕 RST | 49 | I2C0_SDA | 屏幕复位 |
| 屏幕 SCK | 60 | SPI1_CLK | SPI 时钟 |
| 屏幕 SDI | 62 | SPI1_MOSI | SPI 数据输出 |
| 屏幕 CS | 63 | SPI1_CS | SPI 片选 |


软件方面
分为视觉和pid驱动两个总线程
视觉最终要得出的参数就是偏差值，摄像头大概达到100帧以上120帧左右
pid用5ms中断，每5ms读一次偏差值来驱动电机  速度环采用增量式pid，转向环采用位置式pid
然后车辆运行的代码要另写，不能直接放到main文件里类似于这种的
#include "main.hpp"

#define LQ_APP_NONE          0
#define LQ_APP_CAR_RUNTIME   1

#define LQ_DEMO_NONE         0
#define LQ_DEMO_GPIO_OUTPUT  1
#define LQ_DEMO_GPIO_INPUT   2
#define LQ_DEMO_PWM          3
#define LQ_DEMO_GTIM_PWM     4
#define LQ_DEMO_ENCODER_PWM  5
#define LQ_DEMO_MOTOR        6
#define LQ_DEMO_IMAGE        7
#define LQ_DEMO_IMAGE_MOTOR  8

#ifndef LQ_APP_TARGET
#define LQ_APP_TARGET LQ_APP_NONE  // eg: LQ_APP_CAR_RUNTIME / LQ_APP_NONE
#endif

#ifndef LQ_DEMO_TARGET
#define LQ_DEMO_TARGET LQ_DEMO_ENCODER_PWM // eg: LQ_DEMO_PWM / LQ_DEMO_MOTOR / LQ_DEMO_NONE      
#endif

int main()
{
#if LQ_APP_TARGET == LQ_APP_CAR_RUNTIME
    (void)CarRuntime_RunCameraLoop(true, 160, 120, 120, 1000, 20 * 1000, 20 * 1000);
#elif LQ_DEMO_TARGET == LQ_DEMO_GPIO_OUTPUT
    lq_log_info("Run demo: GPIO output");
    lq_gpio_output_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_GPIO_INPUT
    lq_log_info("Run demo: GPIO input");
    lq_gpio_input_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_PWM
    lq_log_info("Run demo: PWM");
    lq_pwm_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_GTIM_PWM
    lq_log_info("Run demo: GTIM PWM");
    lq_gtim_pwm_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_ENCODER_PWM
    lq_log_info("Run demo: encoder PWM");
    lq_encoder_pwm_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_MOTOR
    lq_log_info("Run demo: motor");
    lq_motor_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_IMAGE
    lq_log_info("Run demo: image");
    lq_image_demo();
#elif LQ_DEMO_TARGET == LQ_DEMO_IMAGE_MOTOR
    lq_log_info("Run demo: image+motor");
    lq_image_motor_demo();
#else
    lq_log_info("No app or demo selected. Set LQ_APP_TARGET for the formal runtime, or LQ_DEMO_TARGET for testing.");

    while (1)
    {
        usleep(100 * 1000);
    }
#endif

    return 0;
}



人机交互
### 4.5 显示与三按键调参

负责人于 2026-08-30 确认实车已经换回 TFT1.8。当前实车目标配置如下：

| 功能 | 当前配置 |
|---|---|
| 屏幕 | TFT1.8，竖屏，RGB565，不带触摸 |
| 设备节点 | `/dev/LQ_TFT_1.8` |
| 物理显示区 | 约 128×160 |
| 驱动逻辑画布 | 132×162 |
| 帧缓冲映射 | 48 KiB（3×16 KiB） |
| SPI | SPI1，Mode 0，最高 50 MHz |
| D/C、RST、CS | GPIO48、GPIO49、GPIO63 |
| UP | GPIO44，低电平有效 |
| DOWN | GPIO45，低电平有效 |
| OK | GPIO80，低电平有效 |
| 按键接法 | GPIO—按键—GND，每路 10 kΩ 上拉到 3.3 V，禁止接 5 V |
| 按键时序 | 20 ms 扫描，30 ms 消抖，OK 长按 800 ms 返回 |

当前仓库的 `user_app/board_config.hpp` 和 `user_app/hmi/hmi.cpp` 已同步为 `/dev/LQ_TFT_1.8`、132×162 逻辑画布、48 KiB 映射以及 `_IO('t', ...)` ioctl 协议，且交叉编译已通过。完成板端显示方向、颜色、按键、预览和行驶休眠验证前，只能视为“代码已切换”，不能视为“实车 HMI 已验收”。

速度/转向 PID、基础速度和 `PWM MAX` 只在用户选择 `SAVE` 后发布和写盘；写盘使用临时文件、`fsync` 和重命名，配置带 CRC32。

速度页支持左右轮独立 `L KP/L KI/L KD`、`R KP/R KI/R KD`，基础速度与 `PWM MAX` 共用。参数区滚动显示，SAVE 同时发布并保存两组 PID；V7 配置兼容读取 V4～V6，旧共用 PID 在必要的单位换算后复制给两轮。此功能代码已加入，交叉编译和板端按键/保存验证仍待完成。



Vofa+
在电脑上面能
