#ifndef USER_APP_BOARD_CONFIG_HPP
#define USER_APP_BOARD_CONFIG_HPP

#include <cstdint>

// 硬件参数统一入口：以后新增或修改同类配置，只在这里定义，使用处直接引用。
// 引脚沿用龙邱 SDK 选择器，包含通道和复用信息，不可直接替换成裸 GPIO 数字。
// 宏在使用处由 SDK 解析，本文件不加载寄存器驱动，便于视觉和控制在电脑上检查。

// 电机接线：左 PWM GPIO82、方向 GPIO22；右 PWM GPIO81、方向 GPIO21。
#define BOARD_LEFT_MOTOR_PWM_PIN     ATIM_PWM1_PIN82
#define BOARD_RIGHT_MOTOR_PWM_PIN    ATIM_PWM0_PIN81
#define BOARD_LEFT_MOTOR_DIR_PIN     PIN_22
#define BOARD_RIGHT_MOTOR_DIR_PIN    PIN_21
#define BOARD_MOTOR_PWM_POLARITY     ATIM_PWM_POL_INV

// 电调：独立 PWM2 / GPIO66，不占用编码器的 PWM0/1 或电机的 ATIM。
#define BOARD_ESC_PWM_PIN            PWM2_PIN66
#define BOARD_ESC_PWM_POLARITY       PWM_POL_INV

// 尾灯均高电平点亮、低电平熄灭；76/83仅作普通GPIO，不启用ATIM或SPI3复用。
#define BOARD_TAIL_LIGHT_PINS        PIN_76, PIN_83, PIN_24, PIN_23
#define BOARD_TAIL_LIGHT_ON_LEVEL    GPIO_HIGH
#define BOARD_TAIL_LIGHT_OFF_LEVEL   GPIO_LOW

// 编码器接线：左脉冲 GPIO64、方向 GPIO72；右脉冲 GPIO65、方向 GPIO73。
#define BOARD_LEFT_ENCODER_PULSE_PIN  ENC_PWM0_PIN64
#define BOARD_RIGHT_ENCODER_PULSE_PIN ENC_PWM1_PIN65
#define BOARD_LEFT_ENCODER_DIR_PIN    PIN_72
#define BOARD_RIGHT_ENCODER_DIR_PIN   PIN_73

namespace board
{
// 电机：频率单位 Hz；前进方向电平 true=高、false=低。
constexpr unsigned kMotorPwmFrequencyHz = 10000;
constexpr int kMotorPwmMax = 7000; // 软件输出硬上限，占空比70%。
constexpr bool kLeftMotorForwardHigh = false;
constexpr bool kRightMotorForwardHigh = true;

// 电调占空比单位为0.01%：500=5%=1ms，1000=10%=2ms（50Hz）。
constexpr unsigned kEscPwmFrequencyHz = 50;
constexpr unsigned kEscPwmDutyMin = 500;
constexpr unsigned kEscPwmDutyMax = 1000;
constexpr unsigned kEscPwmDutyIdle = 500; // 启动、关闭负压及失效时的待机信号。
constexpr unsigned kEscPwmDutyStart = 600; // 上位机首次开启负压的默认占空比6%。
constexpr unsigned kPressureLeadTimeMs = 1000; // 负压开启时，巡航电机启动前等待1秒。

// 编码器及机械尺寸：轮径单位 m，传动比为编码器转数/车轮转数。
constexpr int kLeftEncoderForwardSign = -1;
constexpr int kRightEncoderForwardSign = 1;
constexpr double kEncoderLinesPerRevolution = 1024.0;
constexpr double kWheelDiameterM = 0.064;
constexpr double kEncoderToWheelRatio = 2.26;
// SDK 的 LQ_NUM_ENCODER_LINE 当前为512；换算仍用 SDK线数/上述实际线数，保留现有比例。

// 已确认的BLE6A20无线串口；诊断时与serial-getty互斥，不改现有引脚复用。
constexpr char kDiagnosticUartDevice[] = "/dev/ttyS1";
constexpr unsigned kDiagnosticUartBaud = 115200;

// IMU：当前巡航使用 MPU6050；I2C 地址为 AD0 决定的7位地址。
constexpr char kImuI2cDevice[] = "/dev/i2c-5";
constexpr std::uint8_t kImuI2cAddress = 0x68;
// 只联调入口的默认Z方向；动力模式仍要求启动参数明确给出 +1/-1。
constexpr int kDefaultGyroZSign = -1;
// 备用 LSM6DSR 接口的默认 SPI 时钟；不切换当前使用的 IMU。
constexpr std::uint32_t kImuSpiSpeedHz = 1000000;

// 正式摄像头：FPS为请求值；当前视觉坐标、标定和协议按160×120设计。
// 分辨率不是任意可调项，改变它还需核对算法坐标、标定及电脑端协议。
constexpr char kCameraDevice[] = "/dev/video0";
constexpr int kCameraWidth = 160;
constexpr int kCameraHeight = 120;
constexpr int kCameraFps = 90;
constexpr int kStreamFps = 30;

// 2026-11-02：固定相机、地面平铺横向A4，297×210mm。
// 160×120原图像素；远左、远右、近右、近左。半像素表示二值像素外边界，
// 二值截图角点约有0.5～1像素不确定性，尚未通过多位置实测尺度验收。
constexpr float kGroundImageCorners[4][2] = {
    {64.5f, 53.5f}, {89.5f, 53.5f},
    {94.5f, 67.5f}, {59.5f, 68.5f}
};
constexpr float kGroundWidthMm = 297.0f;
constexpr float kGroundLengthMm = 210.0f;

// 与自主开发工程相同的TFT1.8和三按键，已由用户确认接线相同。
constexpr char kDisplayDevice[] = "/dev/LQ_TFT_1.8";
constexpr int kDisplayWidth = 132, kDisplayHeight = 162;
constexpr unsigned kDisplayMapBytes = 3 * 16384;
constexpr int kButtonUpGpio = 44, kButtonDownGpio = 45, kButtonOkGpio = 80;
constexpr int kButtonPollMs = 20, kButtonDebounceMs = 30, kButtonLongMs = 800;

}

#endif
