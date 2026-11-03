#ifndef USER_APP_CRUISE_CONTROL_HPP
#define USER_APP_CRUISE_CONTROL_HPP

#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <utility>
#include "board_route.hpp"

namespace cruise
{
enum class RingDriveAction { Open, Start, Keep, Stop, Close };
using RingDriveCommand = std::function<const char*(RingDriveAction)>;
struct PidGains
{
    double kp, ki, kd;
};

struct TurnSchedule
{
    bool enabled = false; // 旧协议保留固定P，新调参协议启用按视觉偏差插值。
    double kp_high = 3.0;
    double low_px = 5.0, high_px = 20.0; // 沿用控制偏差标尺，不是160宽画面的原生像素。
};

// 集中放置实车待调参数；这些初值不是已验证的巡航参数。
// 速度单位为米/秒，角速度为度/秒，PWM 满量程为 10000。
struct Config
{
    int gyro_z_sign = 0; // 原始 Z 乘此符号后右转为正；0 表示尚未确认，禁止控制输出。
    double target_mps = 0.30; // 直行目标车速，不通过PWM猜测速度。
    int max_pwm = 5000;
    int left_limit = 5000, right_limit = 5000;
    double max_turn_mps = 0.30; // 每侧速度修正上限；允许内轮反转。
    double vision_gain = 2.0; // 每像素偏差对应的期望角速度。
    double max_yaw_dps = 720.0; // 期望角速度限制为正负720度/秒，不是累计转角。
    PidGains turn{3.0, 0.0, 0.0}; // 位置式PD，Ki必须为0；先算毫米/秒修正，最后乘0.001。
    PidGains speed{2000.0, 4000.0, 0.0}; // 左右共用待调增益，分别保存误差和PWM状态。
    TurnSchedule schedule;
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
    bool vision_predicted = false; // 可参与缓降期转向，但不能刷新最后可靠视觉帧时间。
    bool board_vision = false; // 绕障窗口的逐帧控制结果。
    bool ring_vision = false; // 环岛调试独立视觉来源，禁止混用普通巡航的旧帧。
    BoardRouteCommand board_route;
};

enum class Status { Ready, BadConfig, UnknownDirection, BadVision, BadImu, BadEncoder, BadPeriod, VisionGrace };
const char* status_name(Status status);
bool valid_config(const Config& config);

struct Output
{
    Status status = Status::BadVision;
    std::uint64_t vision_loss_deadline_ns = 0; // 停帧/识别丢线时有效，最后有效板端视觉帧后500ms截止。
    double target_mps = 0.0, max_turn_mps = 0.0; // 当前实际采用的速度配置。
    double turn_kp = 0.0;
    double turn_kd = 0.0;
    double deviation_px = 0.0; // 本拍实际用于控制的偏差，含现有保持/预测规则。
    double target_yaw_dps = 0.0;
    double measured_yaw_dps = 0.0;
    bool yaw_valid = false;
    bool angle_valid = false;
    double target_angle_deg = 0.0, angle_deg = 0.0;
    double yaw_error_dps = 0.0; // 目标减反馈，右转为正。
    double control_dt_s = 0.0; // 实际计算间隔；启动首拍采用0.005秒。
    double turn_mps = 0.0; // 正值右转：左轮目标速度增加，右轮减少。
    bool turn_at_limit = false, left_at_limit = false, right_at_limit = false; // 到达各自计算限幅。
    double left_target_mps = 0.0, right_target_mps = 0.0;
    int left_pwm = 0;
    int right_pwm = 0;
    BoardRouteFeedback route;
};

enum class MotorMode { Stopped, Manual, Cruise, SpeedTest, YawTest };
enum class MotionSource { None, Encoder, Gyro };
constexpr double kStationaryWheelToleranceMm=3; // 冻结图允许的每轮净位移，不是轮速死区。
struct MotorState
{
    int left_pwm = 0, right_pwm = 0; // 最后实际提交驱动的门控后指令，不是波形测量。
    int left_calculated_pwm = 0, right_calculated_pwm = 0; // 控制器限幅后、动力使能前。
    std::uint64_t control_age_ms = 999999; // 控制样本年龄；不使用手动指令心跳年龄。
    int left_limit = 5000, right_limit = 5000;
    MotorMode mode = MotorMode::Stopped;
    bool powered = false;
    bool board_cruise = false;
    bool ring_cruise = false; // mode仍为Cruise，单独标记环岛窗口所有权。
    double target_mps = 0.0; // 当前配置的基础目标；停车时也回读，不代表车辆正在行驶。
    std::uint64_t age_ms = 0;
    double left_target_mps = 0.0, right_target_mps = 0.0;
    double left_mps = 0.0, right_mps = 0.0;
    double target_yaw_dps = 0.0, measured_yaw_dps = 0.0;
    bool yaw_valid = false;
    bool angle_valid = false;
    double target_angle_deg = 0.0, angle_deg = 0.0;
    BoardRouteFeedback route;
    MotionSource motion_source=MotionSource::None;
    std::uint64_t motion_epoch=0,gyro_motion_epoch=0;
    std::uint64_t motion_age_ms=0; // 最近一次超出静止容差后经过的时间。
    double left_position_mm=0,right_position_mm=0; // 冻结检查专用近零滤波位移估计，并非行驶里程或硬件累计脉冲。
};

// SDK 读数按其线数计算转/秒；实际编码器线数、传动比和轮径见 board_config.hpp。
// 不是累计计数，不能再除以控制周期；前进校正左 -1、右 +1。
double wheel_speed_mps(double sdk_rate, int sdk_lines, int forward_sign);

class Controller
{
public:
    explicit Controller(const Config& config) : config_(config) {}
    Output step(const Input& input, std::uint64_t now_ns);
    Output speed_test_step(const Input& input, std::uint64_t now_ns);
    Output yaw_test_step(const Input& input, std::uint64_t now_ns);
    bool configure_yaw_test(double target_dps, double kp, double kd);
    bool configure_angle_test(double target_deg, double angle_kp, double rate_limit,
                              const Input& input, std::uint64_t now_ns);
    bool configure_speed_test(double target_mps, PidGains speed, int left_limit, int right_limit);
    void reset();
    bool configure_speed(double target_mps, double max_turn_mps, double turn_kp = 3.0,
                         int left_limit = 5000, int right_limit = 5000, double turn_kd = 0.0,
                         PidGains speed = {2000.0, 4000.0, 0.0}, TurnSchedule schedule = {});
    bool configure(const Config& config);
    double target_mps() const { return config_.target_mps; }

private:
    Output path_step(const Input& input, std::uint64_t now_ns, bool yaw_test);
    struct SpeedState
    {
        double error = 0.0, derivative = 0.0, pwm = 0.0;
        bool initialized = false;
    };
    double speed_step(SpeedState& state, double target, double measured, double dt, int pwm_limit);
    SpeedState left_speed_, right_speed_;
    Config config_;
    std::uint64_t previous_ns_ = 0;
    double turn_error_ = 0.0;
    bool turn_initialized_ = false;
    double test_target_mps_ = 0.0;
    double test_yaw_dps_ = 0.0, test_yaw_kp_ = 0.0, test_yaw_kd_ = 0.0;
    bool angle_hold_ = false;
    double angle_target_ = 0, angle_kp_ = 0, angle_rate_limit_ = 0;
    double angle_deg_ = 0, angle_previous_rate_ = 0;
    std::uint64_t angle_previous_ns_ = 0;
    double last_deviation_px_ = 0.0;
    std::uint64_t vision_loss_ns_ = 0, last_vision_ns_ = 0;
    std::uint64_t prediction_ns_ = 0;
    double prediction_deviation_px_ = 0;
    BoardRouteFollower route_;
    bool route_handover_=false;
    double handover_speed_=0,handover_yaw_=0;
};

// 网络启停与控制步进共享一把锁；停车回调与PWM写入不可交错。write不可回调本对象。
class RemoteSession
{
public:
    RemoteSession(const Config& config, bool drive, std::function<void(int, int)> write)
        : controller_(config), drive_(drive), write_(std::move(write)),
          max_pwm_(config.max_pwm), left_limit_(config.left_limit), right_limit_(config.right_limit) {}
    const char* arm(std::uint64_t now, double target_mps = 0.30, double max_turn_mps = 0.30, double turn_kp = 3.0,
                    int left_limit = 5000, int right_limit = 5000, double turn_kd = 0.0,
                    PidGains speed = {2000.0, 4000.0, 0.0}, TurnSchedule schedule = {}, bool ring = false, bool board = false);
    const char* ring_heartbeat(std::uint64_t now);
    bool configure(const Config& config); // 仅停车时更新；不启用输出。
    // 停显后等待新一拍按原周期约束完成的采样；等待释放控制器锁，不启用电机。
    bool wait_for_control_sample(std::uint64_t after_ns, std::chrono::milliseconds timeout);
    const char* arm_manual(int left_limit, int right_limit);
    const char* speed_test(std::uint64_t now, double target_mps, PidGains speed);
    const char* yaw_test(std::uint64_t now, double target_dps, double kp, double kd, const Config& saved);
    const char* angle_test(std::uint64_t now, double target_deg, double kp, double kd,
                          double angle_kp, double rate_limit, const Config& saved);
    const char* manual_drive(int left, int right, std::uint64_t now);
    MotorState motor_state(std::uint64_t now);
    const char* heartbeat();
    const char* fault(std::uint64_t now);
    void stop();
    void fail(const char* reason); // reason须为生命周期覆盖本对象的ASCII字面量。
    Output step(const Input& input, std::uint64_t now, bool period_ok = true);
private:
    const char* start_turn_test(std::uint64_t now, double target, double kp, double kd,
                               const Config& saved, double angle_kp, double rate_limit);
    std::mutex mutex_;
    std::condition_variable sample_ready_;
    bool latest_period_ok_ = false;
    Controller controller_;
    bool drive_, armed_ = false, permitted_ = false;
    bool manual_ = false;
    bool speed_test_ = false;
    bool yaw_test_ = false;
    bool board_ = false;
    bool ring_ = false;
    std::uint64_t ring_keep_ns_ = 0;
    std::function<void(int, int)> write_;
    void write_pwm(int left, int right); // 调用者持锁；同时更新回传值和实际写入。
    int max_pwm_, left_limit_, right_limit_;
    int actual_left_ = 0, actual_right_ = 0;
    std::uint64_t manual_ns_ = 0;
    const char* fault_ = nullptr;
    bool fatal_ = false;
    std::uint64_t motion_epoch_=0,gyro_motion_epoch_=0,motion_ns_=0;
    double left_position_mm_=0,right_position_mm_=0,motion_left_mm_=0,motion_right_mm_=0;
    double motion_deg_=0,motion_filtered_yaw_=0;
    MotionSource motion_source_=MotionSource::None;
    BoardRouteFeedback route_feedback_;
    Output latest_;
    Input input_;
    std::uint64_t updated_ns_ = 0;
};
} // 巡航命名空间结束
#endif
