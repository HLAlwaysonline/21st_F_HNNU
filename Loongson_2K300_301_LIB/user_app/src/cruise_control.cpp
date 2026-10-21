#include "cruise_control.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cruise
{
namespace
{
constexpr std::uint64_t kVisionLossGraceNs = 300000000;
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
// 检查 PID 增益：P允许正负，I/D非负，拒绝非数和不合理的大数。
bool valid_gains(const PidGains& gains)
    {
        // 拒绝非数和不合理的大数，避免内部运算溢出。
        return std::isfinite(gains.kp) && std::abs(gains.kp) <= 1e6 &&
           std::isfinite(gains.ki) && gains.ki >= 0 && gains.ki <= 1e6 &&
           std::isfinite(gains.kd) && gains.kd >= 0 && gains.kd <= 1e6;
    }
}
// 检查配置是否有效。
bool valid_config(const Config& c)
    {
        return c.gyro_z_sign >= -1 && c.gyro_z_sign <= 1 &&
            c.target_pwm > 0 && c.target_pwm <= c.max_pwm &&
            c.max_pwm > 0 && c.max_pwm <= 7000 &&
            c.left_limit > 0 && c.left_limit <= c.max_pwm &&
            c.right_limit > 0 && c.right_limit <= c.max_pwm &&
            c.max_turn_pwm > 0 && c.max_turn_pwm <= 2 * c.max_pwm &&
            std::isfinite(c.vision_gain) && c.vision_gain > 0 && c.vision_gain <= 100 &&
            std::isfinite(c.max_yaw_dps) && c.max_yaw_dps > 0 && c.max_yaw_dps <= 1000 &&
            valid_gains(c.turn) && std::abs(c.turn.kp) <= 150.0 && c.turn.kd <= 50.0;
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
        case Status::VisionGrace: return "视觉丢失，300毫秒内PWM缓降";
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
// 停车后不保留转向积分和历史周期。
void Controller::reset()
    {
        previous_ns_ = 0;
        turn_error_ = turn_integral_ = 0;
        turn_initialized_ = false;
        last_deviation_px_ = 0.0;
        vision_loss_ns_ = 0;
    }
bool Controller::configure_pwm(int target_pwm, int max_turn_pwm, double turn_kp, int left_limit, int right_limit, double turn_kd)
{
    Config updated = config_;
    updated.target_pwm = target_pwm;
    updated.max_turn_pwm = max_turn_pwm;
    updated.turn.kp = turn_kp;
    updated.turn.kd = turn_kd;
    updated.left_limit = left_limit;
    updated.right_limit = right_limit;
    if (!valid_config(updated)) return false;
    config_ = updated;
    reset();
    return true;
}
// 控制器步进函数，根据输入计算输出。
Output Controller::step(const Input& in, std::uint64_t now)
{
    Output out;
    out.target_pwm = config_.target_pwm;
    out.max_turn_pwm = config_.max_turn_pwm;
    out.turn_kp = config_.turn.kp;
    out.turn_kd = config_.turn.kd;
    Status status = Status::Ready;
    if (!valid_config(config_)) status = Status::BadConfig;
    else if (!fresh(in.vision_ns, now, 100000000) ||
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
    // Only fresh frames with a missing track get a grace period. Camera/IMU,
    // timestamp, encoder and control-period failures still stop immediately.
    if (status == Status::Ready && !in.vision_valid)
    {
        if (!previous_ns_) status = Status::BadVision;
        else
        {
            if (!vision_loss_ns_)
            {
                vision_loss_ns_ = now;
                turn_initialized_ = false;
                turn_integral_ = 0;
            }
            status = now - vision_loss_ns_ >= kVisionLossGraceNs ? Status::BadVision : Status::VisionGrace;
        }
    }
    out.status = status;
    if (status != Status::Ready && status != Status::VisionGrace)
    {
        reset();
        return out;
    }

    double deviation = last_deviation_px_;
    if (status == Status::Ready)
    {
        if (vision_loss_ns_)
        {
            turn_initialized_ = false; // Recovery must not create a D-term target-jump spike.
            turn_integral_ = 0;
        }
        last_deviation_px_ = deviation = in.deviation_px;
        vision_loss_ns_ = 0;
    }
    else
    {
        const double scale = 1.0 - double(now - vision_loss_ns_) / kVisionLossGraceNs;
        out.target_pwm = static_cast<int>(std::lround(config_.target_pwm * scale));
        out.max_turn_pwm = static_cast<int>(std::lround(config_.max_turn_pwm * scale));
        out.vision_loss_deadline_ns = vision_loss_ns_ + kVisionLossGraceNs;
    }

    const double dt = previous_ns_ ? (now - previous_ns_) * 1e-9 : 0.005;
    previous_ns_ = now;
    out.target_yaw_dps = limit(deviation * config_.vision_gain,
                              -config_.max_yaw_dps, config_.max_yaw_dps);
    out.measured_yaw_dps = in.gyro_z_dps * config_.gyro_z_sign;
    const double error = out.target_yaw_dps - out.measured_yaw_dps;
    const double derivative = turn_initialized_ ? (error - turn_error_) / dt : 0;
    // 用户允许内轮反转；修正可越过基础PWM，但实际每轮仍限制在±max_pwm。
    const double turn_limit = out.max_turn_pwm;
    const double integral = turn_integral_ + config_.turn.ki * error * dt;
    const double pd = config_.turn.kp * error + config_.turn.kd * derivative;
    const double candidate = pd + integral;
    // 位置式转向 PID：饱和且误差继续推向饱和方向时暂停积分。
    if (status == Status::Ready &&
        ((candidate >= -turn_limit && candidate <= turn_limit) ||
         (candidate > turn_limit && error < 0) || (candidate < -turn_limit && error > 0)))
        turn_integral_ = integral;
    out.turn_pwm = limit(pd + turn_integral_, -turn_limit, turn_limit);
    turn_error_ = error;
    turn_initialized_ = true;
    const int turn_pwm = static_cast<int>(std::lround(out.turn_pwm));
    out.left_pwm = static_cast<int>(limit(out.target_pwm + turn_pwm, -config_.left_limit, config_.left_limit));
    out.right_pwm = static_cast<int>(limit(out.target_pwm - turn_pwm, -config_.right_limit, config_.right_limit));
    return out;
}
namespace
{
const char* fault_code(Status status)
{
    switch (status)
    {
    case Status::Ready: return nullptr;
    case Status::VisionGrace: return nullptr;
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
void RemoteSession::write_pwm(int left, int right)
{
    const int l = drive_ ? left : 0, r = drive_ ? right : 0;
    write_(l, r);
    actual_left_ = l; actual_right_ = r;
}
const char* RemoteSession::arm(std::uint64_t now, int target_pwm, int max_turn_pwm, double turn_kp,
                               int left_limit, int right_limit, double turn_kd)
{
    std::lock_guard<std::mutex> lock(mutex_);
    // 包括非法参数/重复启动在内的所有启用请求，都先保证旧输出已停止。
    armed_ = permitted_ = manual_ = false;
    controller_.reset();
    write_pwm(0, 0);
    if (fatal_) return fault_;
    if (!fresh(updated_ns_, now, 20000000)) return "control_not_ready";
    if (const char* reason = fault_code(latest_.status)) return reason;
    if (!input_.vision_valid || latest_.status == Status::VisionGrace) return "vision";
    if (!fresh(input_.vision_ns, now, 100000000)) return "vision";
    if (!fresh(input_.imu_ns, now, 20000000)) return "imu";
    if (!controller_.configure_pwm(target_pwm, max_turn_pwm, turn_kp, left_limit, right_limit, turn_kd)) return "config";
    left_limit_ = left_limit; right_limit_ = right_limit;
    armed_ = true; permitted_ = false; fault_ = nullptr;
    return nullptr;
}
const char* RemoteSession::arm_manual(int left_limit, int right_limit)
{
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = permitted_ = manual_ = false;
    controller_.reset(); write_pwm(0, 0);
    if (fatal_) return fault_;
    if (left_limit <= 0 || left_limit > max_pwm_ || right_limit <= 0 || right_limit > max_pwm_)
        return "config";
    left_limit_ = left_limit; right_limit_ = right_limit;
    manual_ = true; manual_ns_ = 0; fault_ = nullptr;
    return nullptr;
}
const char* RemoteSession::manual_drive(int left, int right, std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!manual_ || fatal_) return "disarmed";
    write_pwm(static_cast<int>(limit(left, -left_limit_, left_limit_)),
              static_cast<int>(limit(right, -right_limit_, right_limit_)));
    manual_ns_ = now;
    return nullptr;
}
MotorState RemoteSession::motor_state(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    MotorState state;
    state.left_pwm = actual_left_; state.right_pwm = actual_right_;
    state.left_limit = left_limit_; state.right_limit = right_limit_;
    state.mode = manual_ ? MotorMode::Manual : armed_ ? MotorMode::Cruise : MotorMode::Stopped;
    state.powered = drive_;
    const auto sample = manual_ ? manual_ns_ : updated_ns_;
    state.age_ms = state.mode == MotorMode::Stopped ? 0 :
        (sample && sample <= now ? (now - sample) / 1000000 : 999999);
    return state;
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
        else if (latest_.vision_loss_deadline_ns && now >= latest_.vision_loss_deadline_ns) fault_ = "vision";
        else if (!fresh(input_.vision_ns, now, 100000000)) fault_ = "vision";
        else if (!fresh(input_.imu_ns, now, 20000000)) fault_ = "imu";
        if (fault_)
        {
            armed_ = permitted_ = manual_ = false;
            controller_.reset();
            write_pwm(0, 0);
        }
    }
    return fault_;
}
void RemoteSession::stop()
{
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = permitted_ = manual_ = false;
    controller_.reset();
    write_pwm(0, 0);
}
void RemoteSession::fail(const char* reason)
{
    std::lock_guard<std::mutex> lock(mutex_);
    fault_ = reason; fatal_ = true;
    armed_ = permitted_ = manual_ = false;
    controller_.reset();
    write_pwm(0, 0);
}
Output RemoteSession::step(const Input& input, std::uint64_t now, bool period_ok)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!permitted_) controller_.reset();
    auto output = controller_.step(input, now);
    if (!period_ok) output.status = Status::BadPeriod;
    if (output.status != Status::Ready && output.status != Status::VisionGrace && !manual_)
    {
        if (armed_) fault_ = fault_code(output.status);
        armed_ = permitted_ = false;
        controller_.reset();
    }
    if (!permitted_)
    {
        output.left_pwm = output.right_pwm = 0;
        output.turn_pwm = 0;
    }
    if (!manual_) write_pwm(permitted_ ? output.left_pwm : 0, permitted_ ? output.right_pwm : 0);
    latest_ = output; input_ = input; updated_ns_ = now;
    return output;
}
} // 巡航命名空间结束
