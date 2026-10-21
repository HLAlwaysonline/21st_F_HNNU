#include "cruise_control.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cruise
{
namespace
{
// 限幅函数，返回 value 限制在 [low, high] 范围内的值。
double limit(double value, double low, double high)
    {
        return std::max(low, std::min(high, value));
    }
// 检查时间戳是否有效：非零、未超过当前时间、未超过最大允许年龄。
bool fresh(std::uint64_t timestamp, std::uint64_t now, std::uint64_t max_age)
    {
        return timestamp != 0 && timestamp <= now && now - timestamp <= max_age;
    }
// 检查 PID 增益是否有效：非数、非负、不过大。
bool valid_gains(const PidGains& gains)
    {
        // 拒绝非数和不合理的大数，避免内部运算溢出。
        return std::isfinite(gains.kp) && gains.kp >= 0 && gains.kp <= 1e6 &&
           std::isfinite(gains.ki) && gains.ki >= 0 && gains.ki <= 1e6 &&
           std::isfinite(gains.kd) && gains.kd >= 0 && gains.kd <= 1e6;
    }
}
// 检查配置是否有效。
bool valid_config(const Config& c)
    {
        return c.gyro_z_sign >= -1 && c.gyro_z_sign <= 1 &&
            std::isfinite(c.base_speed_mps) && c.base_speed_mps > 0 &&
            std::isfinite(c.max_speed_mps) && c.max_speed_mps >= c.base_speed_mps && c.max_speed_mps <= 7 &&
            std::isfinite(c.acceleration_mps2) && c.acceleration_mps2 > 0 && c.acceleration_mps2 <= 5 &&
            c.max_pwm > 0 && c.max_pwm <= 7000 &&
            std::isfinite(c.vision_gain) && c.vision_gain > 0 && c.vision_gain <= 100 &&
            std::isfinite(c.max_yaw_dps) && c.max_yaw_dps > 0 && c.max_yaw_dps <= 1000 &&
            valid_gains(c.turn) && valid_gains(c.left) && valid_gains(c.right);
    }
// 将状态枚举转换为中文字符串。
const char* status_name(Status status)
    {
        switch (status)
        {
        case Status::Ready: return "控制有效";
        case Status::BadConfig: return "控制参数非法";
        case Status::UnknownDirection: return "Z轴方向待确认";
        case Status::BadVision: return "视觉无效或超过100毫秒";
        case Status::BadImu: return "IMU无效或超过20毫秒";
        case Status::BadEncoder: return "编码器速度异常";
        case Status::BadPeriod: return "控制间隔异常或超过20毫秒";
        }
        return "未知状态";
    }
// 将 SDK 编码器计数转换为米/秒速度。
double wheel_speed_mps(double sdk_rate, int sdk_lines, int forward_sign)
    {
        if (sdk_lines <= 0 || (forward_sign != -1 && forward_sign != 1))
            return std::numeric_limits<double>::quiet_NaN();
        constexpr double kPi = 3.14159265358979323846;
        return sdk_rate * (sdk_lines / 1024.0) * (kPi * 0.064 / 2.26) * forward_sign;
    }
// 控制器构造函数，初始化配置和状态。
void Controller::reset()
    {
        left_ = SpeedState{};
        right_ = SpeedState{};
        previous_ns_ = 0;
        base_mps_ = turn_error_ = turn_integral_ = 0;
        turn_initialized_ = false;
    }
// 控制器构造函数，初始化配置和状态。
double Controller::speed_step(SpeedState& state, const PidGains& gains,
                              double target, double measured, double dt)
    {
        // 首版只向前驱动：零目标直接清零，不用反转电机进行主动制动。
        if (target <= 0)
        {
            state = SpeedState{};
            return 0;
        }
        const double error = target - measured;
        const double derivative = state.initialized ? (error - state.error) / dt : 0;
        // 增量式 PID：上次实际限幅输出 + 本次 P/I/D 增量，防止饱和后继续累加隐藏输出。
        state.pwm = limit(state.pwm + gains.kp * (error - state.error) +
            gains.ki * error * dt + gains.kd * (derivative - state.derivative), 0, config_.max_pwm);
        state.error = error;
        state.derivative = derivative;
        state.initialized = true;
        return state.pwm;
    }
// 控制器步进函数，根据输入计算输出。
Output Controller::step(const Input& in, std::uint64_t now)
{
    Output out;
    Status status = Status::Ready;
    if (!valid_config(config_)) status = Status::BadConfig;
    else if (!in.vision_valid || !fresh(in.vision_ns, now, 100000000) ||
             !std::isfinite(in.deviation_px) || std::abs(in.deviation_px) > 320)
        status = Status::BadVision;
    else if (!in.imu_valid || !fresh(in.imu_ns, now, 20000000) ||
             !std::isfinite(in.gyro_z_dps) || std::abs(in.gyro_z_dps) > 2000)
        status = Status::BadImu;
    else if (!std::isfinite(in.left_mps) || !std::isfinite(in.right_mps) ||
             std::abs(in.left_mps) > 7 || std::abs(in.right_mps) > 7)
        status = Status::BadEncoder;
    else if (config_.gyro_z_sign == 0) status = Status::UnknownDirection;
    else if (previous_ns_ && (now <= previous_ns_ || now - previous_ns_ > 20000000))
        status = Status::BadPeriod;
    out.status = status;
    if (status != Status::Ready)
    {
        reset();
        return out;
    }

    const double dt = previous_ns_ ? (now - previous_ns_) * 1e-9 : 0.005;
    previous_ns_ = now;
    base_mps_ = std::min(config_.base_speed_mps, base_mps_ + config_.acceleration_mps2 * dt);
    out.target_yaw_dps = limit(in.deviation_px * config_.vision_gain,
                              -config_.max_yaw_dps, config_.max_yaw_dps);
    out.measured_yaw_dps = in.gyro_z_dps * config_.gyro_z_sign;
    const double error = out.target_yaw_dps - out.measured_yaw_dps;
    const double derivative = turn_initialized_ ? (error - turn_error_) / dt : 0;
    const double turn_limit = std::min(base_mps_, config_.max_speed_mps - base_mps_);
    const double integral = turn_integral_ + config_.turn.ki * error * dt;
    const double pd = config_.turn.kp * error + config_.turn.kd * derivative;
    const double candidate = pd + integral;
    // 位置式转向 PID：饱和且误差继续推向饱和方向时暂停积分。
    if ((candidate >= -turn_limit && candidate <= turn_limit) ||
        (candidate > turn_limit && error < 0) || (candidate < -turn_limit && error > 0))
        turn_integral_ = integral;
    out.turn_mps = limit(pd + turn_integral_, -turn_limit, turn_limit);
    turn_error_ = error;
    turn_initialized_ = true;
    out.left_target_mps = base_mps_ + out.turn_mps;
    out.right_target_mps = base_mps_ - out.turn_mps;
    out.left_pwm = static_cast<int>(std::lround(speed_step(left_, config_.left,
        out.left_target_mps, in.left_mps, dt)));
    out.right_pwm = static_cast<int>(std::lround(speed_step(right_, config_.right,
        out.right_target_mps, in.right_mps, dt)));
    return out;
}
namespace
{
const char* fault_code(Status status)
{
    switch (status)
    {
    case Status::Ready: return nullptr;
    case Status::BadConfig: return "config";
    case Status::UnknownDirection: return "gyro_direction";
    case Status::BadVision: return "vision";
    case Status::BadImu: return "imu";
    case Status::BadEncoder: return "encoder";
    case Status::BadPeriod: return "period";
    }
    return "control";
}
}
const char* RemoteSession::arm(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (fatal_) return fault_;
    if (!fresh(updated_ns_, now, 20000000)) return "control_not_ready";
    if (const char* reason = fault_code(latest_.status)) return reason;
    if (!fresh(input_.vision_ns, now, 100000000)) return "vision";
    if (!fresh(input_.imu_ns, now, 20000000)) return "imu";
    armed_ = true; permitted_ = false; fault_ = nullptr;
    controller_.reset();
    return nullptr;
}
const char* RemoteSession::heartbeat()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (fault_) return fault_;
    if (!armed_) return "disarmed";
    permitted_ = true;
    return nullptr;
}
const char* RemoteSession::fault(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (armed_ && !fault_)
    {
        if (!fresh(updated_ns_, now, 20000000)) fault_ = "period";
        else if (!fresh(input_.vision_ns, now, 100000000)) fault_ = "vision";
        else if (!fresh(input_.imu_ns, now, 20000000)) fault_ = "imu";
        if (fault_)
        {
            armed_ = permitted_ = false;
            controller_.reset();
            write_(0, 0);
        }
    }
    return fault_;
}
void RemoteSession::stop()
{
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = permitted_ = false;
    controller_.reset();
    write_(0, 0);
}
void RemoteSession::fail(const char* reason)
{
    std::lock_guard<std::mutex> lock(mutex_);
    fault_ = reason; fatal_ = true;
    armed_ = permitted_ = false;
    controller_.reset();
    write_(0, 0);
}
Output RemoteSession::step(const Input& input, std::uint64_t now, bool period_ok)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!permitted_) controller_.reset();
    auto output = controller_.step(input, now);
    if (!period_ok) { output = {}; output.status = Status::BadPeriod; }
    if (output.status != Status::Ready)
    {
        if (armed_) fault_ = fault_code(output.status);
        armed_ = permitted_ = false;
        controller_.reset();
    }
    if (!permitted_) { const auto status = output.status; output = {}; output.status = status; }
    write_(drive_ && permitted_ ? output.left_pwm : 0, drive_ && permitted_ ? output.right_pwm : 0);
    latest_ = output; input_ = input; updated_ns_ = now;
    return output;
}
} // 巡航命名空间结束
