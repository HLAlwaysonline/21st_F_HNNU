#include "cruise_control.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

namespace
{
cruise::Input fresh(std::uint64_t now)
{
    cruise::Input in;
    in.vision_valid = in.imu_valid = true;
    in.vision_ns = in.imu_ns = now;
    return in;
}
}
int main()
{
    using namespace cruise;
    Config config;
    config.gyro_z_sign = 1;
    std::uint64_t now = 1000000000;
    Controller c(config);
    auto in = fresh(now);
    auto out = c.step(in, now);
    assert(out.status == Status::Ready && out.left_target_mps == 0.3);
    assert(out.left_pwm > 0 && out.left_pwm == out.right_pwm);
    const auto initial = out;
    for (int i = 0; i < 20; ++i)
    {
        now += 5000000;
        out = c.step(fresh(now), now);
    }
    assert(out.left_pwm > initial.left_pwm); // 低于目标时持续增加输出。
    const int before_right = out.right_pwm;
    in = fresh(now + 5000000);
    in.left_mps = 0.6;
    out = c.step(in, now + 5000000);
    assert(out.left_pwm < before_right && out.right_pwm > before_right); // 两轮独立反馈。
    assert(out.left_pwm >= 0); // 正目标超速只减到零，不快速反向制动。

    Controller turning(config);
    in = fresh(now); in.deviation_px = 10;
    out = turning.step(in, now);
    assert(std::abs(out.turn_mps - 0.06) < 1e-9);
    assert(out.left_target_mps > out.right_target_mps && out.left_pwm > out.right_pwm);
    in = fresh(now + 5000000); in.gyro_z_dps = 30;
    out = turning.step(in, now + 5000000);
    assert(out.turn_mps < 0); // 转得过快时修正必须反向。

    assert(turning.configure_speed(0.2, 0.5, 50));
    in = fresh(now); in.deviation_px = 100;
    out = turning.step(in, now);
    assert(out.right_target_mps < 0 && out.right_pwm < 0);
    for (int i = 1; i < 1000; ++i)
    {
        const auto time = now + i * 5000000ULL;
        in = fresh(time); in.deviation_px = 100;
        out = turning.step(in, time);
        assert(std::abs(out.left_pwm) <= 4000 && std::abs(out.right_pwm) <= 4000);
    }

    Controller loss(config);
    loss.step(fresh(now), now);
    in = fresh(now + 5000000); in.vision_valid = false;
    assert(loss.step(in, now + 5000000).status == Status::VisionGrace);
    for (int i = 2; i <= 61; ++i)
    {
        const auto time = now + i * 5000000ULL;
        in = fresh(time); in.vision_valid = false;
        out = loss.step(in, time);
    }
    assert(out.status == Status::BadVision && out.left_pwm == 0 && out.right_pwm == 0);
    out = loss.step(fresh(now + 310000000), now + 310000000);
    assert(out.left_pwm == initial.left_pwm); // 失效后速度积分已清空。

    for (int fault = 0; fault < 5; ++fault)
    {
        Controller invalid(config);
        invalid.step(fresh(now), now);
        auto time = now + 5000000;
        in = fresh(time);
        if (fault == 0) in.vision_ns -= 100000001;
        if (fault == 1) in.imu_ns -= 20000001;
        if (fault == 2) in.left_mps = std::numeric_limits<double>::quiet_NaN();
        if (fault == 3) in.vision_ns = time + 1;
        if (fault == 4) { time += 20000000; in = fresh(time); }
        out = invalid.step(in, time);
        assert(out.status != Status::Ready && out.left_pwm == 0 && out.right_pwm == 0);
    }
    assert(!c.configure_speed(900, 0.3)); // 旧PWM数值不能作为米/秒目标。
    assert(!c.configure_speed(0.3, 0.3, 3, 4000, 4000, 0, {0, 0, 0}));
    assert(std::abs(wheel_speed_mps(2, 512, 1) - 3.14159265358979323846 * 0.064 / 2.26) < 1e-12);
    assert(wheel_speed_mps(-2, 512, -1) > 0);

    // 一阶负载模型检查目标跟踪及负载突变，不代表本车已完成PID标定。
    Controller plant(config);
    double l = 0, r = 0;
    for (int i = 0; i < 3000; ++i)
    {
        const auto time = now + i * 5000000ULL;
        in = fresh(time); in.left_mps = l; in.right_mps = r;
        out = plant.step(in, time);
        const double left_gain = i < 1000 ? 0.0003 : 0.0002;
        l += (out.left_pwm * left_gain - l) * (1 - std::exp(-0.005 / 0.1));
        r += (out.right_pwm * 0.0003 - r) * (1 - std::exp(-0.005 / 0.1));
        assert(std::isfinite(l) && l >= 0 && l < 0.8);
    }
    assert(std::abs(l - 0.3) < 0.01 && std::abs(r - 0.3) < 0.01);

    int left = 0, right = 0;
    RemoteSession remote(config, true, [&](int l, int r) { left = l; right = r; });
    remote.step(fresh(now), now);
    assert(left == 0 && right == 0);
    assert(!remote.arm(now) && left == 0 && !remote.heartbeat());
    remote.step(fresh(now + 5000000), now + 5000000);
    assert(left > 0 && right > 0);
    assert(remote.fault(now + 30000001));
    assert(left == 0 && right == 0 && remote.heartbeat());
    remote.stop();
    RemoteSession check(config, false, [&](int l, int r) { left = l; right = r; });
    check.step(fresh(now), now);
    assert(!check.arm(now) && !check.heartbeat());
    check.step(fresh(now + 5000000), now + 5000000);
    assert(left == 0 && right == 0);
    std::cout << "PASS：双轮速度闭环、方向、限幅、负载、失效清零及动力门控。\n";
}
