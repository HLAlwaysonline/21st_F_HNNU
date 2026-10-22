#ifndef USER_APP_CRUISE_CONTROL_HPP
#define USER_APP_CRUISE_CONTROL_HPP

#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

namespace cruise
{
struct PidGains
{
    double kp, ki, kd;
};

// 集中放置实车待调参数；这些初值不是已验证的巡航参数。
// 速度单位为米/秒，角速度为度/秒，PWM 满量程为 10000。
struct Config
{
    int gyro_z_sign = 0; // 原始 Z 乘此符号后右转为正；0 表示尚未确认，禁止控制输出。
    int target_pwm = 1400; // 直行基础输出，不是速度目标或起转死区补偿。
    int max_pwm = 4000;
    int left_limit = 4000, right_limit = 4000;
    int max_turn_pwm = 2000; // 每侧修正上限，可超过基础PWM使内轮反转，单轮仍限幅±max_pwm。
    double vision_gain = 2.0; // 每像素偏差对应的期望角速度。
    double max_yaw_dps = 90.0;
    PidGains turn{50.0, 0.0, 0.0}; // KP默认50、可调−150～150；负值反转P项，未实车标定。
};

// 控制层不依赖相机或具体 IMU 芯片；运行层把最新结果复制到此处。
struct Input
{
    bool vision_valid = false;
    std::uint64_t vision_ns = 0;
    double deviation_px = 0.0;
    bool imu_valid = false;
    std::uint64_t imu_ns = 0;
    double gyro_z_dps = 0.0; // 已扣零偏，尚未变换安装方向。
    double left_mps = 0.0;
    double right_mps = 0.0;
};

enum class Status { Ready, BadConfig, UnknownDirection, BadVision, BadImu, BadEncoder, BadPeriod, VisionGrace };
const char* status_name(Status status);
bool valid_config(const Config& config);

struct Output
{
    Status status = Status::BadVision;
    std::uint64_t vision_loss_deadline_ns = 0; // 仅识别丢线缓降期间有效，不放宽图像时效。
    int target_pwm = 0, max_turn_pwm = 0; // 当前控制器实际采用的值，不是上位机待应用输入。
    double turn_kp = 0.0;
    double turn_kd = 0.0;
    double target_yaw_dps = 0.0;
    double measured_yaw_dps = 0.0;
    double turn_pwm = 0.0; // 正值右转：左轮加PWM、右轮减PWM。
    int left_pwm = 0;
    int right_pwm = 0;
};

enum class MotorMode { Stopped, Manual, Cruise };
struct MotorState
{
    int left_pwm = 0, right_pwm = 0; // 最后实际提交驱动的门控后指令，不是波形测量。
    int left_limit = 4000, right_limit = 4000;
    MotorMode mode = MotorMode::Stopped;
    bool powered = false;
    std::uint64_t age_ms = 0;
};

// SDK 读数按其线数计算转/秒；本车为 1024 线、编码器/车轮 2.26、轮径 64 mm。
// 不是累计计数，不能再除以控制周期；前进校正左 -1、右 +1。
double wheel_speed_mps(double sdk_rate, int sdk_lines, int forward_sign);

class Controller
{
public:
    explicit Controller(const Config& config) : config_(config) {}
    Output step(const Input& input, std::uint64_t now_ns);
    void reset();
    bool configure_pwm(int target_pwm, int max_turn_pwm, double turn_kp = 50.0,
                       int left_limit = 4000, int right_limit = 4000, double turn_kd = 0.0);

private:
    Config config_;
    std::uint64_t previous_ns_ = 0;
    double turn_error_ = 0.0, turn_integral_ = 0.0;
    bool turn_initialized_ = false;
    double last_deviation_px_ = 0.0;
    std::uint64_t vision_loss_ns_ = 0;
};

// 网络启停与控制步进共享一把锁；停车回调与PWM写入不可交错。write不可回调本对象。
class RemoteSession
{
public:
    RemoteSession(const Config& config, bool drive, std::function<void(int, int)> write)
        : controller_(config), drive_(drive), write_(std::move(write)),
          max_pwm_(config.max_pwm), left_limit_(config.left_limit), right_limit_(config.right_limit) {}
    const char* arm(std::uint64_t now, int target_pwm = 1400, int max_turn_pwm = 2000, double turn_kp = 50.0,
                    int left_limit = 4000, int right_limit = 4000, double turn_kd = 0.0);
    const char* arm_manual(int left_limit, int right_limit);
    const char* manual_drive(int left, int right, std::uint64_t now);
    MotorState motor_state(std::uint64_t now);
    const char* heartbeat();
    const char* fault(std::uint64_t now);
    void stop();
    void fail(const char* reason); // reason须为生命周期覆盖本对象的ASCII字面量。
    Output step(const Input& input, std::uint64_t now, bool period_ok = true);
private:
    std::mutex mutex_;
    Controller controller_;
    bool drive_, armed_ = false, permitted_ = false;
    bool manual_ = false;
    std::function<void(int, int)> write_;
    void write_pwm(int left, int right); // 调用者持锁；同时更新回传值和实际写入。
    int max_pwm_, left_limit_, right_limit_;
    int actual_left_ = 0, actual_right_ = 0;
    std::uint64_t manual_ns_ = 0;
    const char* fault_ = nullptr;
    bool fatal_ = false;
    Output latest_;
    Input input_;
    std::uint64_t updated_ns_ = 0;
};
} // 巡航命名空间结束
#endif
