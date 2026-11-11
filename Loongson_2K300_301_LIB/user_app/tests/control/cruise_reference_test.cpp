#include "cruise_control.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>

namespace
{
cruise::Input sample(std::uint64_t now)
{
    cruise::Input in;
    in.vision_valid = in.imu_valid = true;
    in.vision_ns = in.imu_ns = now;
    return in;
}
double clip(double value, double bound)
{
    return std::max(-bound, std::min(bound, value));
}
void near(double actual, double expected)
{
    assert(std::abs(actual - expected) < 1e-9);
}
// 理工离散递推的数学对照，不引用生产控制器的私有状态或实现。
struct DiscreteWheel
{
    double previous = 0, older = 0, pwm = 0;
    int step(double error, const cruise::PidGains& gain, int bound)
    {
        constexpr double period = 0.005;
        const double kp = gain.kp, ki = gain.ki * period, kd = gain.kd / period;
        pwm = clip(pwm + kp * (error - previous) + ki * error +
                   kd * (error - 2 * previous + older), bound);
        older = previous; previous = error;
        return static_cast<int>(std::lround(pwm));
    }
};
}

int main()
{
    using namespace cruise;
    constexpr std::uint64_t start = 1000000000, tick = 5000000;
    Config config; config.gyro_z_sign = 1;

    // 先从零误差建立历史，再对照固定5ms下含P/I/D的递推、差速符号和限幅状态。
    config.turn = {20, 0, 0}; config.max_turn_mps = 0.8;
    config.speed = {700, 400, 0.75}; config.left_limit = 1200; config.right_limit = 900;
    Controller controller(config);
    DiscreteWheel left, right;
    bool left_saturated = false, right_saturated = false, left_released = false, right_released = false;
    for (int i = 0; i < 300; ++i)
    {
        const auto now = start + i * tick;
        auto in = sample(now);
        in.deviation_px = i == 0 ? 0 : 40 * std::sin(i * 0.31); // 原PID对照限定在无急弯PWM补偿区间。
        in.gyro_z_dps = i == 0 ? 0 : 15 * std::cos(i * 0.17);
        const double yaw = clip(config.vision_gain * in.deviation_px, config.max_yaw_dps);
        const double correction = clip(0.001 * config.turn.kp * (yaw - in.gyro_z_dps), config.max_turn_mps);
        const double left_target = config.target_mps + correction;
        const double right_target = config.target_mps - correction;
        const double left_error = i == 0 ? 0 : 3 * std::sin(i * 0.23);
        const double right_error = i == 0 ? 0 : 3.5 * std::cos(i * 0.41);
        in.left_mps = left_target - left_error;
        in.right_mps = right_target - right_error;
        const auto out = controller.step(in, now);
        assert(out.status == Status::Ready);
        near(out.deviation_px, in.deviation_px);
        near(out.left_target_mps, left_target); near(out.right_target_mps, right_target);
        near(out.yaw_error_dps, yaw - in.gyro_z_dps); near(out.control_dt_s, 0.005);
        assert(out.left_pwm == left.step(left_error, config.speed, config.left_limit));
        assert(out.right_pwm == right.step(right_error, config.speed, config.right_limit));
        assert(out.left_at_limit == (std::abs(left.pwm) >= config.left_limit));
        assert(out.right_at_limit == (std::abs(right.pwm) >= config.right_limit));
        if (left_saturated && !out.left_at_limit) left_released = true;
        if (right_saturated && !out.right_at_limit) right_released = true;
        left_saturated |= out.left_at_limit; right_saturated |= out.right_at_limit;
    }
    assert(left_saturated && right_saturated && left_released && right_released);

    // 持续饱和后下一拍立即使用截断状态，不积累隐藏的超限PWM。
    config = Config{}; config.gyro_z_sign = 1; config.speed = {200, 4000, 0};
    config.left_limit = 400; config.right_limit = 600;
    Controller saturated(config);
    for (int i = 0; i < 1000; ++i)
        saturated.step(sample(start + i * tick), start + i * tick);
    auto overspeed = sample(start + 1000 * tick);
    overspeed.left_mps = 0.6; overspeed.right_mps = 0.3;
    auto released = saturated.step(overspeed, start + 1000 * tick);
    assert(released.left_pwm == 274 && released.right_pwm == 540);
    assert(!released.left_at_limit && !released.right_at_limit);

    // 周期变化时，用独立的未饱和位置式结果对照增量式结果；首拍速度D为0。
    config = Config{}; config.gyro_z_sign = 1; config.speed = {500, 300, 0.25};
    Controller jitter(config);
    std::uint64_t now = start;
    double integral = 0, previous_error = 0;
    for (int i = 0; i < 30; ++i)
    {
        const int interval_ms = i == 0 ? 5 : i % 2 ? 8 : 3;
        if (i) now += interval_ms * 1000000ULL;
        const double dt = interval_ms * 0.001;
        auto in = sample(now); in.left_mps = in.right_mps = 0.02 * i;
        const double error = config.target_mps - in.left_mps;
        integral += error * dt;
        const double derivative = i ? (error - previous_error) / dt : 0;
        const int expected = static_cast<int>(std::lround(config.speed.kp * error +
            config.speed.ki * integral + config.speed.kd * derivative));
        const auto out = jitter.step(in, now);
        near(out.control_dt_s, dt);
        assert(out.left_pwm == expected && out.right_pwm == expected);
        previous_error = error;
    }

    // 严格PD、安装符号、真实dt；首拍/宽限恢复/故障复位/重新配置均不继承旧D。
    config.turn = {2, 0, 0.01}; config.gyro_z_sign = -1; config.max_turn_mps = 2;
    Controller pd(config);
    auto in = sample(start); in.deviation_px = 10; in.gyro_z_dps = -5;
    auto out = pd.step(in, start);
    near(out.measured_yaw_dps, 5); near(out.turn_mps, 0.030);
    in = sample(start + 8000000); in.deviation_px = 12; in.gyro_z_dps = -4;
    out = pd.step(in, start + 8000000);
    near(out.turn_mps, 0.001 * (2 * 20 + 0.01 * (20 - 15) / 0.008));
    in = sample(start + 13000000); in.vision_valid = false;
    assert(pd.step(in, start + 13000000).status == Status::VisionGrace);
    in = sample(start + 18000000); in.deviation_px = -20;
    near(pd.step(in, start + 18000000).turn_mps, -0.080);
    in.imu_valid = false;
    out = pd.step(in, start + 23000000);
    assert(out.status == Status::BadImu && out.left_pwm == 0 && out.control_dt_s == 0);
    in = sample(start + 28000000); in.deviation_px = 20;
    near(pd.step(in, start + 28000000).turn_mps, 0.080);
    assert(pd.configure_speed(0.3, 0.3, 2, 5000, 5000, 0.01));
    in = sample(start + 33000000); in.deviation_px = -20;
    near(pd.step(in, start + 33000000).turn_mps, -0.080);
    in = sample(start + 38000000); in.deviation_px = 100;
    out = pd.step(in, start + 38000000);
    assert(out.turn_at_limit && out.turn_mps == 0.3);

    config.turn.ki = 1;
    assert(!valid_config(config));
    Controller invalid(config);
    out = invalid.step(sample(start), start);
    assert(out.status == Status::BadConfig && out.left_pwm == 0 && out.right_pwm == 0);
    std::cout << "PASS：理工离散递推对照、变周期PID、严格PD、复位及限幅观测。\n";
}
