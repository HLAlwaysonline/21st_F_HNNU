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
    double base_speed_mps = 0.20;
    double max_speed_mps = 0.40;
    double acceleration_mps2 = 0.30;
    int max_pwm = 1600;
    double vision_gain = 2.0; // 每像素偏差对应的期望角速度。
    double max_yaw_dps = 90.0;
    PidGains turn{0.003, 0.0, 0.0}; // 输出为每侧的速度修正量，首轮先调比例。
    PidGains left{800.0, 400.0, 0.0};
    PidGains right{800.0, 400.0, 0.0};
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

enum class Status { Ready, BadConfig, UnknownDirection, BadVision, BadImu, BadEncoder, BadPeriod };
const char* status_name(Status status);
bool valid_config(const Config& config);

struct Output
{
    Status status = Status::BadVision;
    double target_yaw_dps = 0.0;
    double measured_yaw_dps = 0.0;
    double turn_mps = 0.0; // 正值右转：左轮加速、右轮减速。
    double left_target_mps = 0.0;
    double right_target_mps = 0.0;
    int left_pwm = 0;
    int right_pwm = 0;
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

private:
    struct SpeedState
    {
        double error = 0.0, derivative = 0.0, pwm = 0.0;
        bool initialized = false;
    };
    double speed_step(SpeedState& state, const PidGains& gains,
                      double target, double measured, double dt);
    Config config_;
    SpeedState left_, right_;
    std::uint64_t previous_ns_ = 0;
    double base_mps_ = 0.0;
    double turn_error_ = 0.0, turn_integral_ = 0.0;
    bool turn_initialized_ = false;
};

// 网络启停与控制步进共享一把锁；停车回调与PWM写入不可交错。write不可回调本对象。
class RemoteSession
{
public:
    RemoteSession(const Config& config, bool drive, std::function<void(int, int)> write)
        : controller_(config), drive_(drive), write_(std::move(write)) {}
    const char* arm(std::uint64_t now);
    const char* heartbeat();
    const char* fault(std::uint64_t now);
    void stop();
    void fail(const char* reason); // reason须为生命周期覆盖本对象的ASCII字面量。
    Output step(const Input& input, std::uint64_t now, bool period_ok = true);
private:
    std::mutex mutex_;
    Controller controller_;
    bool drive_, armed_ = false, permitted_ = false;
    std::function<void(int, int)> write_;
    const char* fault_ = nullptr;
    bool fatal_ = false;
    Output latest_;
    Input input_;
    std::uint64_t updated_ns_ = 0;
};
} // 巡航命名空间结束
#endif
