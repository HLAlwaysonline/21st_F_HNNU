#include "cruise_control.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

namespace
{
using namespace cruise;
Input good_input(std::uint64_t now)
{
    Input input;
    input.vision_valid = input.imu_valid = true;
    input.vision_ns = input.imu_ns = now;
    return input;
}
void assert_zero(const Output& out)
{
    assert(out.left_pwm == 0 && out.right_pwm == 0);
    assert(out.left_target_mps == 0 && out.right_target_mps == 0);
}
}

int main()
{
    using namespace cruise;
    constexpr std::uint64_t start = 1000000000;
    Config config;
    auto input = good_input(start);
    Controller unknown(config);
    assert(unknown.step(input, start).status == Status::UnknownDirection);
    assert_zero(unknown.step(input, start));
    config.gyro_z_sign = 1;
    assert(valid_config(config));

    // 1024线的物理一转/秒在512线SDK中显示为2；两侧前进统一为正。
    const double expected = 3.14159265358979323846 * 0.064 / 2.26;
    assert(std::abs(wheel_speed_mps(2, 512, 1) - expected) < 1e-12);
    assert(std::abs(wheel_speed_mps(-2, 512, -1) - expected) < 1e-12);
    assert(std::isnan(wheel_speed_mps(1, 512, 0)));

    // 视觉偏右时左轮快；实际右转超过目标时修正必须向左，不能形成正反馈。
    Controller controller(config);
    input.deviation_px = 10;
    auto out = controller.step(input, start);
    assert(out.status == Status::Ready && out.target_yaw_dps == 20);
    assert(out.left_target_mps > out.right_target_mps);
    input = good_input(start + 5000000);
    input.gyro_z_dps = 30;
    out = controller.step(input, start + 5000000);
    assert(out.turn_mps < 0 && out.left_target_mps < out.right_target_mps);
    config.gyro_z_sign = -1;
    Controller reversed(config);
    input.gyro_z_dps = -30;
    out = reversed.step(input, start + 5000000);
    assert(out.measured_yaw_dps == 30 && out.turn_mps < 0);
    config.gyro_z_sign = 1;

    // 旧视觉、旧IMU、未来时间、非数速度和异常周期必须清零，不复用上一拍输出。
    const Status statuses[] = {Status::BadVision, Status::BadImu, Status::BadVision,
                              Status::BadEncoder, Status::BadPeriod};
    for (int fault = 0; fault < 5; ++fault)
    {
        Controller c(config);
        for (int n = 0; n < 100; ++n)
            c.step(good_input(start + n * 5000000ULL), start + n * 5000000ULL);
        auto now = start + 500000000;
        auto bad = good_input(now);
        if (fault == 0) bad.vision_ns = now - 100000001;
        if (fault == 1) bad.imu_ns = now - 20000001;
        if (fault == 2) bad.vision_ns = now + 1;
        if (fault == 3) bad.left_mps = std::numeric_limits<double>::quiet_NaN();
        if (fault == 4) { now += 20000000; bad = good_input(now); }
        const auto failed = c.step(bad, now);
        assert(failed.status == statuses[fault]);
        assert_zero(failed);
        // 无动力联调允许重新观察；运行层负责动力模式故障锁停。
        const auto reset = c.step(good_input(now + 5000000), now + 5000000);
        assert(reset.status == Status::Ready && reset.left_target_mps <= 0.001501);
    }

    // 输出饱和后测得超速，PWM应及时下降，不能保留隐藏的积分积累。
    Config limited = config;
    limited.max_pwm = 50;
    Controller saturation(limited);
    for (int n = 0; n < 2000; ++n)
    {
        const auto now = start + n * 5000000ULL;
        out = saturation.step(good_input(now), now);
        assert(out.left_pwm <= 50 && out.left_pwm >= 0);
    }
    input = good_input(start + 10000000000ULL);
    input.left_mps = input.right_mps = 0.5;
    out = saturation.step(input, input.vision_ns);
    assert(out.left_pwm == 0 && out.right_pwm == 0);

    // 简化一阶电机模型只验证闭环计算，不作为实车PID标定。
    Controller simulation(config);
    double speed = 0;
    std::uint64_t now = start;
    for (int n = 0; n < 3000; ++n)
    {
        const double dt = (n % 2 == 0) ? 0.004 : 0.006;
        now += static_cast<std::uint64_t>(dt * 1e9);
        input = good_input(now);
        input.left_mps = input.right_mps = speed;
        out = simulation.step(input, now);
        assert(out.status == Status::Ready);
        assert(out.left_pwm == out.right_pwm && out.left_pwm >= 0 && out.left_pwm <= config.max_pwm);
        speed += (out.left_pwm / 1000.0 - speed) * (1 - std::exp(-dt / 0.08));
        assert(speed >= 0 && speed < 0.5);
    }
    assert(std::abs(speed - config.base_speed_mps) < 0.01);

    Config bad = config;
    bad.turn.kp = std::numeric_limits<double>::infinity();
    Controller invalid(bad);
    assert(invalid.step(good_input(now), now).status == Status::BadConfig);
    assert_zero(invalid.step(good_input(now), now));
    // 对外输出门控：初始化和仅ARM均不行驶，收到心跳后才允许输出。
    int actual_left = 0, actual_right = 0;
    config.gyro_z_sign = -1;
    RemoteSession remote(config, true, [&](int left, int right) {
        actual_left = left; actual_right = right;
    });
    now += 100000000;
    remote.step(good_input(now), now);
    assert(actual_left == 0 && actual_right == 0);
    assert(remote.arm(now) == nullptr);
    remote.step(good_input(now + 5000000), now + 5000000);
    assert(actual_left == 0 && actual_right == 0);
    assert(remote.heartbeat() == nullptr);
    remote.step(good_input(now + 10000000), now + 10000000);
    assert(actual_left > 0 && actual_right > 0);
    remote.stop();
    assert(actual_left == 0 && actual_right == 0);
    assert(remote.heartbeat() != nullptr); // 停车后迟到的心跳不可重新启用。
    remote.step(good_input(now + 15000000), now + 15000000);
    assert(remote.arm(now + 15000000) == nullptr && remote.heartbeat() == nullptr);
    remote.step(good_input(now + 20000000), now + 20000000);
    assert(actual_left > 0);
    // 控制采集线程卡住时，网络检查也能清零，不必等采集返回。
    assert(remote.fault(now + 45000001) != nullptr);
    assert(actual_left == 0 && actual_right == 0);
    RemoteSession check_only(config, false, [&](int left, int right) {
        actual_left = left; actual_right = right;
    });
    check_only.step(good_input(now), now);
    assert(check_only.arm(now) == nullptr && check_only.heartbeat() == nullptr);
    const auto calculated = check_only.step(good_input(now + 5000000), now + 5000000);
    assert(calculated.left_pwm > 0 && actual_left == 0 && actual_right == 0);
    check_only.fail("control_io");
    check_only.step(good_input(now + 10000000), now + 10000000);
    assert(check_only.arm(now + 10000000) != nullptr && check_only.heartbeat() != nullptr);
    assert(actual_left == 0 && actual_right == 0);
    std::cout << "巡航控制及远程输出门控检查通过。\n";
}
