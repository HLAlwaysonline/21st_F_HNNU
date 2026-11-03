#include "cruise_control.hpp"
#include "board_config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cruise
{
namespace
{
constexpr std::uint64_t kVisionLossGraceNs = 500000000;
constexpr double kFrozenWheelNoiseMps=.05; // 本车静止SDK库值±1约0.0445m/s；仅冻结检查用。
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
            std::isfinite(c.target_mps) && c.target_mps > 0 && c.target_mps <= 7.0 &&
            c.max_pwm > 0 && c.max_pwm <= 5000 &&
            c.left_limit > 0 && c.left_limit <= c.max_pwm &&
            c.right_limit > 0 && c.right_limit <= c.max_pwm &&
            std::isfinite(c.max_turn_mps) && c.max_turn_mps > 0 && c.max_turn_mps <= 7.0 &&
            std::isfinite(c.vision_gain) && c.vision_gain > 0 && c.vision_gain <= 100 &&
            std::isfinite(c.max_yaw_dps) && c.max_yaw_dps > 0 && c.max_yaw_dps <= 1000 &&
            valid_gains(c.turn) && c.turn.ki == 0 && std::abs(c.turn.kp) <= 150.0 && c.turn.kd <= 50.0 &&
            (!c.schedule.enabled || (c.turn.kp >= 0 && std::isfinite(c.schedule.kp_high) &&
             c.schedule.kp_high >= c.turn.kp && c.schedule.kp_high <= 150 &&
             std::isfinite(c.schedule.low_px) && std::isfinite(c.schedule.high_px) &&
             c.schedule.low_px >= 0 && c.schedule.high_px > c.schedule.low_px && c.schedule.high_px <= 320)) &&
            valid_gains(c.speed) && c.speed.kp >= 0 && c.speed.kp <= 100000 &&
            c.speed.ki <= 100000 && c.speed.kd <= 10000 && (c.speed.kp > 0 || c.speed.ki > 0);
    }
// 将状态枚举转换为中文字符串。
const char* status_name(Status status)
    {
        switch (status)
        {
        case Status::Ready: return "控制有效";
        case Status::BadConfig: return "控制参数非法";
        case Status::UnknownDirection: return "Z轴方向待确认";
        case Status::BadVision: return "视觉未就绪、数据非法或连续无有效结果达到500毫秒";
        case Status::BadImu: return "IMU无效或超过20毫秒";
        case Status::BadEncoder: return "编码器速度异常";
        case Status::BadPeriod: return "控制间隔异常或超过20毫秒";
        case Status::VisionGrace: return "视觉停帧或丢线，500毫秒内目标速度缓降";
        }
        return "未知状态";
    }
// 将 SDK 已换算的转速转换为米/秒，不再除以控制周期。
double wheel_speed_mps(double sdk_rate, int sdk_lines, int forward_sign)
    {
        if (sdk_lines <= 0 || (forward_sign != -1 && forward_sign != 1))
            return std::numeric_limits<double>::quiet_NaN();
        constexpr double kPi = 3.14159265358979323846;
        return sdk_rate * (sdk_lines / board::kEncoderLinesPerRevolution) *
            (kPi * board::kWheelDiameterM / board::kEncoderToWheelRatio) * forward_sign;
    }
// 停车后不保留双轮PID、转向误差和历史周期。
void Controller::reset()
    {
        left_speed_ = SpeedState{};
        right_speed_ = SpeedState{};
        previous_ns_ = 0;
        turn_error_ = 0;
        turn_initialized_ = false;
        last_deviation_px_ = 0.0;
        vision_loss_ns_ = last_vision_ns_ = 0;
        prediction_ns_ = 0; prediction_deviation_px_ = 0;
        route_.reset();
        route_handover_=false;handover_speed_=handover_yaw_=0;
        angle_hold_ = false;
        angle_deg_ = angle_previous_rate_ = 0;
        angle_previous_ns_ = 0;
    }
bool Controller::configure_speed(double target_mps, double max_turn_mps, double turn_kp, int left_limit, int right_limit, double turn_kd, PidGains speed, TurnSchedule schedule)
{
    Config updated = config_;
    updated.target_mps = target_mps;
    updated.max_turn_mps = max_turn_mps;
    updated.speed = speed;
    updated.turn.kp = turn_kp;
    updated.turn.kd = turn_kd;
    updated.left_limit = left_limit;
    updated.right_limit = right_limit;
    updated.schedule = schedule;
    return configure(updated);
}
bool Controller::configure(const Config& config)
{
    if (!valid_config(config)) return false;
    config_ = config;
    reset();
    return true;
}
bool Controller::configure_speed_test(double target, PidGains gains, int left_limit, int right_limit)
{
    Config candidate = config_;
    // 零速仅由调试入口接受，不能覆盖原有巡航目标。
    if (!std::isfinite(target) || target < 0 || target > 7) return false;
    candidate.speed = gains;
    candidate.left_limit = left_limit; candidate.right_limit = right_limit;
    if (!valid_config(candidate)) return false;
    config_ = candidate;
    test_target_mps_ = target;
    return true; // 调试中改目标/增益不清空历史，零速继续计算制动输出。
}
bool Controller::configure_yaw_test(double target, double kp, double kd)
{
    if (!std::isfinite(target) || std::abs(target) > std::min(720.0, config_.max_yaw_dps) ||
        !std::isfinite(kp) || kp < 0 || kp > 150 || !std::isfinite(kd) || kd < 0 || kd > 50)
        return false;
    test_yaw_dps_ = target; test_yaw_kp_ = kp; test_yaw_kd_ = kd;
    angle_hold_ = false;
    return true; // 测试值不覆盖巡航配置、分段增益和速度PID。
}
bool Controller::configure_angle_test(double target, double kp, double rate_limit, const Input& input, std::uint64_t now)
{
    if (!std::isfinite(target) || std::abs(target) > 360 || !std::isfinite(kp) || kp <= 0 || kp > 20 ||
        !std::isfinite(rate_limit) || rate_limit < 1 || rate_limit > std::min(720.0, config_.max_yaw_dps) ||
        !input.imu_valid || !fresh(input.imu_ns, now, 20000000) || !config_.gyro_z_sign ||
        !std::isfinite(input.gyro_z_dps) || std::abs(input.gyro_z_dps) > 2000) return false;
    angle_hold_ = true; angle_target_ = target; angle_kp_ = kp; angle_rate_limit_ = rate_limit;
    angle_deg_ = 0; angle_previous_ns_ = now;
    angle_previous_rate_ = input.gyro_z_dps * config_.gyro_z_sign;
    return true; // 零位只在显式启动时建立，到位/拨动均不重置。
}

// 两轮独立增量式PID，增益共用，误差/PWM历史互不影响。
double Controller::speed_step(SpeedState& state, double target, double measured, double dt, int pwm_limit)
{
    // 零目标和目标换向均持续闭环；只有停车、失效或重新配置才清空历史。
    const double error = target - measured;
    const double derivative = state.initialized ? (error - state.error) / dt : 0;
    const auto& gain = config_.speed;
    // 保存限幅后PWM作为下一拍递推基值，保持理工式输出截断行为。
    const double requested = state.pwm + gain.kp * (error - state.error) +
        gain.ki * error * dt + gain.kd * (derivative - state.derivative);
    // PWM方向由闭环计算决定，允许用反向PWM减速，独立保留每轮正负限幅。
    state.pwm = limit(requested, -pwm_limit, pwm_limit);
    state.error = error; state.derivative = derivative;
    state.initialized = true;
    return state.pwm;
}
Output Controller::speed_test_step(const Input& in, std::uint64_t now)
{
    Output out;
    // 仅供遥测显示，IMU缺失或无效仍不影响独立轮速闭环。
    out.yaw_valid = config_.gyro_z_sign != 0 && in.imu_valid && fresh(in.imu_ns, now, 20000000) &&
        std::isfinite(in.gyro_z_dps) && std::abs(in.gyro_z_dps) <= 2000;
    if (out.yaw_valid) out.measured_yaw_dps = in.gyro_z_dps * config_.gyro_z_sign;
    out.status = Status::Ready;
    if (!valid_config(config_)) out.status = Status::BadConfig;
    else if (!std::isfinite(in.left_mps) || !std::isfinite(in.right_mps) ||
        std::abs(in.left_mps) > 7 || std::abs(in.right_mps) > 7)
        out.status = Status::BadEncoder;
    else if (previous_ns_ && (now <= previous_ns_ || now - previous_ns_ > 20000000))
        out.status = Status::BadPeriod;
    if (out.status != Status::Ready) { reset(); return out; }
    const double dt = previous_ns_ ? (now - previous_ns_) * 1e-9 : 0.005;
    previous_ns_ = now;
    out.control_dt_s = dt;
    out.target_mps = out.left_target_mps = out.right_target_mps = test_target_mps_;
    out.left_pwm = static_cast<int>(std::lround(speed_step(left_speed_, test_target_mps_, in.left_mps, dt, config_.left_limit)));
    out.right_pwm = static_cast<int>(std::lround(speed_step(right_speed_, test_target_mps_, in.right_mps, dt, config_.right_limit)));
    out.left_at_limit = std::abs(left_speed_.pwm) >= config_.left_limit;
    out.right_at_limit = std::abs(right_speed_.pwm) >= config_.right_limit;
    return out;
}
// 控制器步进函数，根据输入计算输出。
Output Controller::step(const Input& in, std::uint64_t now)
{
    return path_step(in, now, false);
}
Output Controller::yaw_test_step(const Input& in, std::uint64_t now)
{
    return path_step(in, now, true);
}
Output Controller::path_step(const Input& in, std::uint64_t now, bool yaw_test)
{
    Output out;
    out.target_mps = yaw_test ? 0.0 : config_.target_mps;
    out.max_turn_mps = config_.max_turn_mps;
    out.turn_kp = yaw_test ? test_yaw_kp_ : config_.turn.kp;
    out.turn_kd = yaw_test ? test_yaw_kd_ : config_.turn.kd;
    out.yaw_valid = config_.gyro_z_sign != 0 && in.imu_valid && fresh(in.imu_ns, now, 20000000) &&
        std::isfinite(in.gyro_z_dps) && std::abs(in.gyro_z_dps) <= 2000;
    if (out.yaw_valid) out.measured_yaw_dps = in.gyro_z_dps * config_.gyro_z_sign;
    Status status = Status::Ready;
    if(!yaw_test && in.board_route.stop)status=Status::BadVision;
    else if(route_.active() && !in.board_route.valid && !route_.completed_continuous())status=Status::BadVision;
    else if (!valid_config(config_)) status = Status::BadConfig;
    else if (!yaw_test && (in.vision_ns > now || !std::isfinite(in.deviation_px) || std::abs(in.deviation_px) > 320))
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
    // 两种情况共用最后有效帧的500ms期限：新帧识别丢线，或相机停帧超过100ms。
    // 同一旧帧、倒序帧和重复无效帧都不能刷新期限；恢复必须收到新的有效帧。
    const bool observed = in.vision_valid && !in.vision_predicted && fresh(in.vision_ns, now, kVisionLossGraceNs) &&
        in.vision_ns >= last_vision_ns_;
    const bool new_frame = observed && in.vision_ns > last_vision_ns_;
    if (!yaw_test && status == Status::Ready && new_frame)
    {
        if (last_vision_ns_ && in.vision_ns - last_vision_ns_ > kVisionLossGraceNs)
            status = Status::BadVision; // 迟到的恢复帧不能撤销已经到期的停车。
        else if (last_vision_ns_ || fresh(in.vision_ns, now, 100000000))
        {
            last_deviation_px_ = in.deviation_px;
            last_vision_ns_ = in.vision_ns;
            prediction_ns_ = 0;
            if (vision_loss_ns_) turn_initialized_ = false;
        }
    }
    const bool usable = observed && fresh(in.vision_ns, now, 100000000) &&
        (!vision_loss_ns_ || new_frame);
    if (!yaw_test && status == Status::Ready && !usable)
    {
        if (!last_vision_ns_ || now - last_vision_ns_ >= kVisionLossGraceNs)
            status = Status::BadVision;
        else
        {
            if (!vision_loss_ns_)
            {
                vision_loss_ns_ = now;
                turn_initialized_ = false;
            }
            status = Status::VisionGrace;
        }
    }
    out.status = status;
    if (status != Status::Ready && status != Status::VisionGrace)
    {
        reset();
        return out;
    }

    double deviation = yaw_test ? 0.0 : last_deviation_px_;
    if (status == Status::Ready)
    {
        vision_loss_ns_ = 0;
    }
    else
    {
        // 预测只改变缓降期间的转向依据；不更新last_vision_ns_或失效截止时间。
        if (in.vision_valid && in.vision_predicted && fresh(in.vision_ns, now, 100000000) &&
            in.vision_ns > last_vision_ns_ && in.vision_ns >= prediction_ns_)
        {
            if (in.vision_ns > prediction_ns_)
            { prediction_ns_ = in.vision_ns; prediction_deviation_px_ = in.deviation_px; }
            deviation = prediction_deviation_px_;
        }
        out.vision_loss_deadline_ns = last_vision_ns_ + kVisionLossGraceNs;
        const double scale = double(out.vision_loss_deadline_ns - now) /
            double(out.vision_loss_deadline_ns - vision_loss_ns_);
        out.target_mps = config_.target_mps * scale;
        // 缓降只减前进速度；差速上限不随剩余时间降低，保留救弯能力。
    }

    const double dt = previous_ns_ ? (now - previous_ns_) * 1e-9 : 0.005;
    out.control_dt_s = dt;
    previous_ns_ = now;
    out.deviation_px = deviation;
    out.target_yaw_dps = yaw_test ? test_yaw_dps_ : limit(deviation * config_.vision_gain,
                              -config_.max_yaw_dps, config_.max_yaw_dps);
    if (!yaw_test && in.board_route.valid) {
        if ((!in.board_vision && !in.board_route.continuous) ||
            (in.board_vision && in.board_route.continuous) || in.ring_vision || !usable) {out.status=Status::BadVision;reset();return out;}
        out.route=route_.update(in.board_route,dt,out.measured_yaw_dps,in.left_mps,in.right_mps,config_.target_mps,config_.max_yaw_dps);
        if(out.route.stage==RouteStage::Fault) {out.status=Status::BadVision;reset();return out;}
        if(out.route.stage==RouteStage::Done && !in.board_route.continuous)return out;
        if(out.route.stage==RouteStage::Done) {
            if(in.board_route.lane_valid && !std::isfinite(in.board_route.lane_deviation_px)) {out.status=Status::BadVision;reset();return out;}
            if(!route_handover_) {handover_speed_=out.route.speed_mps;handover_yaw_=out.route.yaw_dps;route_handover_=true;}
            const double speed=in.board_route.lane_valid?config_.target_mps:out.route.speed_mps;
            handover_speed_+=limit(speed-handover_speed_,-in.board_route.decel_mps2*dt,in.board_route.accel_mps2*dt);
            const double desired=limit(in.board_route.lane_valid?in.board_route.lane_deviation_px*config_.vision_gain:out.route.yaw_dps,
                -config_.max_yaw_dps,config_.max_yaw_dps);
            handover_yaw_+=limit(desired-handover_yaw_,-config_.max_yaw_dps*4*dt,config_.max_yaw_dps*4*dt);
            out.target_mps=handover_speed_;out.target_yaw_dps=handover_yaw_;out.route.allow_black=false;
        } else {route_handover_=false;out.target_mps=out.route.speed_mps;out.target_yaw_dps=limit(out.route.yaw_dps,-config_.max_yaw_dps,config_.max_yaw_dps);}
        // 四点路径没有图像像素偏差；用同一角速度对应的普通偏差选择同一份分段P。
        deviation=out.target_yaw_dps/config_.vision_gain;out.deviation_px=deviation;
    } else if(!yaw_test && route_.active()) {
        route_.reset();route_handover_=false;
    }
    if(!yaw_test && !in.board_route.valid && (in.board_route.continuous || route_handover_)) {
        const auto& r=in.board_route;
        if(!std::isfinite(r.speed_mps) || r.speed_mps<.05 || r.speed_mps>7 ||
            !std::isfinite(r.accel_mps2) || r.accel_mps2<.05 || r.accel_mps2>5 ||
            !std::isfinite(r.decel_mps2) || r.decel_mps2<.05 || r.decel_mps2>5 || in.board_vision || in.ring_vision) {
            out.status=Status::BadVision;reset();return out;
        }
        if(!route_handover_) {handover_speed_=std::max(0.,(in.left_mps+in.right_mps)*.5);route_handover_=true;}
        const double target=in.board_route.continuous?std::min(r.speed_mps,out.target_mps):out.target_mps;
        handover_speed_+=limit(target-handover_speed_,-r.decel_mps2*dt,r.accel_mps2*dt);
        out.target_mps=std::min(out.target_mps,handover_speed_);
        if(!in.board_route.continuous && std::abs(handover_speed_-target)<.001)route_handover_=false;
    }
    if (!yaw_test && config_.schedule.enabled)
    {
        const auto& s = config_.schedule;
        const double ratio = limit((std::abs(deviation) - s.low_px) / (s.high_px - s.low_px), 0, 1);
        out.turn_kp = config_.turn.kp + ratio * (s.kp_high - config_.turn.kp);
    }
    if (yaw_test && angle_hold_)
    {
        if (now < angle_previous_ns_ || now - angle_previous_ns_ > 20000000)
        { out.status = Status::BadPeriod; reset(); return out; }
        // 控制线程实际时间间隔梯形积分；新鲜IMU门控通过后才累计，不用网络/图像时间。
        angle_deg_ += (angle_previous_rate_ + out.measured_yaw_dps) * 0.5 * (now - angle_previous_ns_) * 1e-9;
        angle_previous_ns_ = now; angle_previous_rate_ = out.measured_yaw_dps;
        out.angle_valid = true; out.target_angle_deg = angle_target_; out.angle_deg = angle_deg_;
        out.target_yaw_dps = limit((angle_target_ - angle_deg_) * angle_kp_, -angle_rate_limit_, angle_rate_limit_);
    }
    const double error = out.target_yaw_dps - out.measured_yaw_dps;
    out.yaw_error_dps = error;
    const double derivative = turn_initialized_ ? (error - turn_error_) / dt : 0;
    // 外环增益单位沿用毫米/秒，进入目标速度计算前统一换算为米/秒。
    const double turn_limit = out.max_turn_mps;
    const double pd = 0.001 * (out.turn_kp * error + out.turn_kd * derivative);
    out.turn_mps = limit(pd, -turn_limit, turn_limit);
    out.turn_at_limit = std::abs(pd) >= turn_limit;
    turn_error_ = error;
    turn_initialized_ = true;
    out.left_target_mps = limit(out.target_mps + out.turn_mps, -7.0, 7.0);
    out.right_target_mps = limit(out.target_mps - out.turn_mps, -7.0, 7.0);
    out.left_pwm = static_cast<int>(std::lround(speed_step(left_speed_, out.left_target_mps, in.left_mps, dt, config_.left_limit)));
    out.right_pwm = static_cast<int>(std::lround(speed_step(right_speed_, out.right_target_mps, in.right_mps, dt, config_.right_limit)));
    out.left_at_limit = std::abs(left_speed_.pwm) >= config_.left_limit;
    out.right_at_limit = std::abs(right_speed_.pwm) >= config_.right_limit;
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
const char* RemoteSession::arm(std::uint64_t now, double target_mps, double max_turn_mps, double turn_kp,
                               int left_limit, int right_limit, double turn_kd, PidGains speed, TurnSchedule schedule, bool ring, bool board)
{
    std::lock_guard<std::mutex> lock(mutex_);
    // 包括非法参数/重复启动在内的所有启用请求，都先保证旧输出已停止。
    armed_ = permitted_ = manual_ = speed_test_ = yaw_test_ = ring_ = board_ = false;
    controller_.reset();
    write_pwm(0, 0);
    if (fatal_) return fault_;
    if (!fresh(updated_ns_, now, 20000000)) return "control_not_ready";
    if (const char* reason = fault_code(latest_.status)) return reason;
    if (!input_.vision_valid || input_.vision_predicted || latest_.status == Status::VisionGrace) return "vision";
    if ((ring && board) || input_.ring_vision != ring || input_.board_vision != board) return "vision_source";
    if (input_.board_route.valid && ((!board && !input_.board_route.continuous) || !valid_board_route(input_.board_route)))return "route";
    if (!fresh(input_.vision_ns, now, 100000000)) return "vision";
    if (!fresh(input_.imu_ns, now, 20000000)) return "imu";
    if (!controller_.configure_speed(target_mps, max_turn_mps, turn_kp, left_limit, right_limit, turn_kd, speed, schedule)) return "config";
    route_feedback_={};
    left_limit_ = left_limit; right_limit_ = right_limit;
    armed_ = permitted_ = true; fault_ = nullptr;ring_=ring;board_=board;ring_keep_ns_=now;
    return nullptr;
}
bool RemoteSession::configure(const Config& config)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (armed_ || manual_ || !controller_.configure(config)) return false;
    permitted_ = false;
    left_limit_ = config.left_limit; right_limit_ = config.right_limit;
    write_pwm(0, 0);
    return true;
}
bool RemoteSession::wait_for_control_sample(std::uint64_t after_ns, std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lock(mutex_);
    const bool notified = sample_ready_.wait_for(lock, timeout, [&] {
        return fatal_ || (latest_period_ok_ && updated_ns_ > after_ns && input_.imu_ns > after_ns);
    });
    return notified && !fatal_;
}
const char* RemoteSession::arm_manual(int left_limit, int right_limit)
{
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = permitted_ = manual_ = speed_test_ = yaw_test_ = ring_ = board_ = false;
    controller_.reset(); write_pwm(0, 0);
    if (fatal_) return fault_;
    if (left_limit <= 0 || left_limit > max_pwm_ || right_limit <= 0 || right_limit > max_pwm_)
        return "config";
    left_limit_ = left_limit; right_limit_ = right_limit;
    manual_ = true; manual_ns_ = 0; fault_ = nullptr;
    return nullptr;
}
const char* RemoteSession::speed_test(std::uint64_t now, double target, PidGains gains)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if ((armed_ && !speed_test_) || manual_) return "busy";
    if (fatal_) return fault_;
    if (!fresh(updated_ns_, now, 20000000)) return "control_not_ready";
    if (!std::isfinite(input_.left_mps) || !std::isfinite(input_.right_mps) ||
        std::abs(input_.left_mps) > 7 || std::abs(input_.right_mps) > 7) return "encoder";
    if (!controller_.configure_speed_test(target, gains, left_limit_, right_limit_)) return "config";
    if (!speed_test_) { controller_.reset(); write_pwm(0, 0); }
    armed_ = permitted_ = speed_test_ = true; fault_ = nullptr;
    return nullptr;
}
const char* RemoteSession::yaw_test(std::uint64_t now, double target, double kp, double kd, const Config& saved)
{
    return start_turn_test(now, target, kp, kd, saved, 0, 0);
}
const char* RemoteSession::angle_test(std::uint64_t now, double target, double kp, double kd,
                                     double angle_kp, double rate_limit, const Config& saved)
{
    if (!std::isfinite(angle_kp) || angle_kp <= 0 || !std::isfinite(kp) || kp <= 0) return "config";
    return start_turn_test(now, target, kp, kd, saved, angle_kp, rate_limit);
}
const char* RemoteSession::start_turn_test(std::uint64_t now, double target, double kp, double kd,
                                          const Config& saved, double angle_kp, double rate_limit)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if ((armed_ && (!yaw_test_ || angle_kp > 0 || latest_.angle_valid)) || manual_) return "busy";
    if (fatal_) return fault_;
    if (!fresh(updated_ns_, now, 20000000)) return "control_not_ready";
    if (!input_.imu_valid || !fresh(input_.imu_ns, now, 20000000) ||
        !std::isfinite(input_.gyro_z_dps) || std::abs(input_.gyro_z_dps) > 2000) return "imu";
    if (!std::isfinite(input_.left_mps) || !std::isfinite(input_.right_mps) ||
        std::abs(input_.left_mps) > 7 || std::abs(input_.right_mps) > 7) return "encoder";
    if (!saved.gyro_z_sign) return "gyro_direction";
    // 首次进入采用板端保存值，应用目标时不重置速度环历史。
    if (!yaw_test_ && !controller_.configure(saved)) return "config";
    if (!controller_.configure_yaw_test(angle_kp > 0 ? 0 : target, kp, kd)) return "config";
    if (!yaw_test_) { controller_.reset(); write_pwm(0, 0); latest_ = Output{}; }
    if (angle_kp > 0 && !controller_.configure_angle_test(target, angle_kp, rate_limit, input_, now)) return "config";
    left_limit_ = saved.left_limit; right_limit_ = saved.right_limit;
    armed_ = permitted_ = yaw_test_ = true; fault_ = nullptr;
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
    state.mode = manual_ ? MotorMode::Manual : speed_test_ ? MotorMode::SpeedTest : yaw_test_ ? MotorMode::YawTest : armed_ ? MotorMode::Cruise : MotorMode::Stopped;
    state.powered = drive_;
    state.ring_cruise = ring_ && armed_;
    state.board_cruise = board_ && armed_;
    state.target_mps = controller_.target_mps();
    state.left_mps = input_.left_mps; state.right_mps = input_.right_mps;
    if (armed_ && permitted_)
    {
        state.left_calculated_pwm = latest_.left_pwm;
        state.right_calculated_pwm = latest_.right_pwm;
        state.left_target_mps = latest_.left_target_mps;
        state.right_target_mps = latest_.right_target_mps;
        state.target_yaw_dps = latest_.target_yaw_dps;
    }
    state.yaw_valid = latest_.yaw_valid && fresh(input_.imu_ns, now, 20000000);
    state.measured_yaw_dps = state.yaw_valid ? latest_.measured_yaw_dps : 0;
    state.angle_valid = state.yaw_valid && armed_ && permitted_ && latest_.angle_valid;
    if (state.angle_valid)
    { state.target_angle_deg = latest_.target_angle_deg; state.angle_deg = latest_.angle_deg; }
    const auto sample = manual_ ? manual_ns_ : updated_ns_;
    state.control_age_ms = updated_ns_ && updated_ns_ <= now ? (now-updated_ns_)/1000000 : 999999;
    // 停车后也报告控制样本年龄，避免采集线程停止后把旧轮速标成实时值。
    state.age_ms = sample && sample <= now ? (now - sample) / 1000000 : 999999;
    state.route=route_feedback_;
    state.route.allow_black=state.route.allow_black && armed_ && permitted_ && (board_ || input_.board_route.continuous);
    state.motion_epoch=motion_epoch_;state.gyro_motion_epoch=gyro_motion_epoch_;state.motion_source=motion_source_;
    state.left_position_mm=left_position_mm_;state.right_position_mm=right_position_mm_;
    state.motion_age_ms=motion_ns_ && now>=motion_ns_?(now-motion_ns_)/1000000:0;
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
const char* RemoteSession::ring_heartbeat(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if(fault_)return fault_;
    if((!ring_ && !board_) || !armed_)return "disarmed";
    if(!fresh(ring_keep_ns_,now,500000000))return "ring_timeout";
    ring_keep_ns_=now;return nullptr;
}
const char* RemoteSession::fault(std::uint64_t now)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (armed_ && !fault_)
    {
        if (!fresh(updated_ns_, now, 20000000)) fault_ = "period";
        else if (!speed_test_ && !yaw_test_ && latest_.vision_loss_deadline_ns && now >= latest_.vision_loss_deadline_ns) fault_ = "vision";
        else if (!speed_test_ && !yaw_test_ && !latest_.vision_loss_deadline_ns && !fresh(input_.vision_ns, now, kVisionLossGraceNs)) fault_ = "vision";
        else if (!speed_test_ && !fresh(input_.imu_ns, now, 20000000)) fault_ = "imu";
        if (fault_)
        {
            armed_ = permitted_ = manual_ = speed_test_ = yaw_test_ = ring_ = board_ = false;
            controller_.reset();
            write_pwm(0, 0);
        }
    }
    return fault_;
}
void RemoteSession::stop()
{
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = permitted_ = manual_ = speed_test_ = yaw_test_ = ring_ = board_ = false;
    controller_.reset();
    write_pwm(0, 0);
}
void RemoteSession::fail(const char* reason)
{
    std::lock_guard<std::mutex> lock(mutex_);
    fault_ = reason; fatal_ = true;
    armed_ = permitted_ = manual_ = speed_test_ = yaw_test_ = ring_ = board_ = false;
    controller_.reset();
    write_pwm(0, 0);
    sample_ready_.notify_all();
}
Output RemoteSession::step(const Input& input, std::uint64_t now, bool period_ok)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!permitted_) controller_.reset();
    const double motion_dt=updated_ns_ && now>updated_ns_ && now-updated_ns_<=20000000?(now-updated_ns_)*1e-9:0;
    if(!motion_ns_)motion_ns_=now;
    if(std::isfinite(input.left_mps) && std::isfinite(input.right_mps)) {
        // 近零抖动不会因随机正负不平衡而漂移；代价是本检查不识别噪声带内的慢推。
        if(std::abs(input.left_mps)>kFrozenWheelNoiseMps)left_position_mm_+=input.left_mps*1000*motion_dt;
        if(std::abs(input.right_mps)>kFrozenWheelNoiseMps)right_position_mm_+=input.right_mps*1000*motion_dt;
    }
    // 仅冻结图的运动检查：200ms平滑、0.2度/秒近零带，再按正负积分。
    // 不把静止时正负1度/秒噪声整流成持续转动；执行器/转向反馈仍用原始校正样本。
    if(input.imu_valid && std::isfinite(input.gyro_z_dps) && motion_dt>0) {
        motion_filtered_yaw_+=motion_dt/(.2+motion_dt)*(input.gyro_z_dps-motion_filtered_yaw_);
        if(std::abs(motion_filtered_yaw_)>.2)motion_deg_+=motion_filtered_yaw_*motion_dt;
    }
    const bool wheels_moved=std::abs(left_position_mm_-motion_left_mm_)>=kStationaryWheelToleranceMm ||
        std::abs(right_position_mm_-motion_right_mm_)>=kStationaryWheelToleranceMm;
    const bool yaw_moved=std::abs(motion_deg_)>=.5 || std::abs(motion_filtered_yaw_)>1;
    if(wheels_moved || yaw_moved) {
        ++motion_epoch_;motion_source_=wheels_moved?MotionSource::Encoder:MotionSource::Gyro;
        motion_ns_=now;
        if(wheels_moved) {motion_left_mm_=left_position_mm_;motion_right_mm_=right_position_mm_;}
        if(yaw_moved) {++gyro_motion_epoch_;motion_deg_=0;}
    }
    auto effective=input;
    effective.board_route.valid=input.board_route.valid && armed_ &&
        (board_ || (input.board_route.continuous && !ring_ && !input.board_vision && !input.ring_vision));
    auto output = speed_test_ ? controller_.speed_test_step(effective, now) :
        yaw_test_ ? controller_.yaw_test_step(effective, now) : controller_.step(effective, now);
    if (!period_ok) output.status = Status::BadPeriod;
    // 短暂漏目标/停帧复用普通巡航已有500ms缓降；错误来源/预测和窗口失联仍立即停。
    if(armed_ && (ring_ || board_) && (input.ring_vision!=ring_ || input.board_vision!=board_ || input.vision_predicted))output.status=Status::BadVision;
    if(armed_ && board_ && (!input.vision_valid || !fresh(input.vision_ns,now,100000000)))output.status=Status::BadVision;
    if(armed_ && (ring_ || board_) && !fresh(ring_keep_ns_,now,500000000))output.status=Status::BadVision;
    if(effective.board_route.valid || effective.board_route.stop) {
        if(output.route.stage!=RouteStage::Idle)route_feedback_=output.route;
        if(output.status!=Status::Ready) {
            route_feedback_.stage=RouteStage::Fault;route_feedback_.allow_black=false;
            route_feedback_.reason=output.route.stage==RouteStage::Fault?output.route.reason:
                fault_code(output.status)?fault_code(output.status):"vision";
        } else if(output.route.stage==RouteStage::Done && !effective.board_route.continuous) {
            armed_=permitted_=board_=false;controller_.reset();
        }
    }
    if (output.status != Status::Ready && output.status != Status::VisionGrace && !manual_)
    {
        if (armed_) fault_ = fault_code(output.status);
        armed_ = permitted_ = speed_test_ = yaw_test_ = ring_ = board_ = false;
        controller_.reset();
    }
    if (!permitted_)
    {
        output.left_pwm = output.right_pwm = 0;
        output.turn_mps = 0;
        output.left_target_mps = output.right_target_mps = 0;
        output.turn_at_limit = output.left_at_limit = output.right_at_limit = false;
    }
    if (!manual_) write_pwm(permitted_ ? output.left_pwm : 0, permitted_ ? output.right_pwm : 0);
    latest_ = output; input_ = input; updated_ns_ = now;
    latest_period_ok_ = period_ok && output.status != Status::BadPeriod;
    sample_ready_.notify_all();
    return output;
}
} // 巡航命名空间结束
