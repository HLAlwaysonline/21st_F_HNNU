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
    assert(config.max_pwm == 7000 && config.left_limit == 7000 && config.right_limit == 7000);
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
    assert(out.left_pwm < 0); // 正目标超速时允许反向PWM减速。

    // 急弯内轮目标为零时仍按编码器闭环，不能直接清零PWM或每拍重置积分。
    for (const double measured : {0.2, -0.2})
    {
        Controller braking(config);
        in = fresh(now); in.deviation_px = 35; in.gyro_z_dps = -30; in.right_mps = measured;
        out = braking.step(in, now);
        assert(out.right_target_mps == 0 && out.right_pwm * measured < 0);
        const int first_braking = out.right_pwm;
        in = fresh(now + 5000000); in.deviation_px = 35; in.gyro_z_dps = -30; in.right_mps = measured;
        out = braking.step(in, now + 5000000);
        assert(std::abs(out.right_pwm) > std::abs(first_braking));
        braking.reset();
        in.right_mps = 0;
        out = braking.step(in, now + 5000000);
        assert(out.right_target_mps == 0 && out.right_pwm == 0);
    }

    Config reverse = config;
    reverse.max_turn_mps = 0.6;
    reverse.turn.kp = 50;
    Controller reverse_braking(reverse);
    in = fresh(now); in.deviation_px = 35; in.right_mps = -0.6;
    out = reverse_braking.step(in, now);
    assert(out.right_target_mps < 0 && out.right_pwm > 0); // 反转超速对称地用正PWM减速。

    Config yaw_config = config; yaw_config.vision_gain = 4;
    Controller yaw_limit(yaw_config);
    for (const int side : {-1, 1})
    {
        yaw_limit.reset();
        in = fresh(now); in.deviation_px = side * 200;
        out = yaw_limit.step(in, now);
        assert(out.target_yaw_dps == side * 720);
        in = fresh(now + 5000000); in.deviation_px = side * 150;
        out = yaw_limit.step(in, now + 5000000);
        assert(out.target_yaw_dps == side * 600); // 原360上限以上、720以内的目标完整保留。
    }

    Config gain_config = config; gain_config.vision_gain = 20;
    assert(valid_config(gain_config));
    Controller gain_controller(gain_config);
    in = fresh(now); in.deviation_px = 10; in.gyro_z_dps = 99;
    out = gain_controller.step(in, now);
    assert(out.target_yaw_dps == 200); // 目标比例换算不取陀螺仪反馈。
    in = fresh(now + 5000000); in.deviation_px = -40;
    assert(gain_controller.step(in, now + 5000000).target_yaw_dps == -720);
    for (double gain : {0., -1., 20.01, std::numeric_limits<double>::quiet_NaN()})
    { gain_config.vision_gain = gain; assert(!valid_config(gain_config)); }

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
    for (int i = 1; i < 2000; ++i)
    {
        const auto time = now + i * 5000000ULL;
        in = fresh(time); in.deviation_px = 100;
        out = turning.step(in, time);
        assert(std::abs(out.left_pwm) <= 7000 && std::abs(out.right_pwm) <= 7000);
    }
    assert(out.left_pwm == 7000 && out.right_pwm == -7000); // 两轮正负输出可到7000上限。

    Controller loss(config);
    loss.step(fresh(now), now);
    in = fresh(now + 5000000); in.vision_valid = false;
    assert(loss.step(in, now + 5000000).status == Status::VisionGrace);
    for (int i = 2; i <= 100; ++i)
    {
        const auto time = now + i * 5000000ULL;
        in = fresh(time); in.vision_valid = false;
        out = loss.step(in, time);
    }
    assert(out.status == Status::BadVision && out.left_pwm == 0 && out.right_pwm == 0);
    out = loss.step(fresh(now + 505000000), now + 505000000);
    assert(out.left_pwm == initial.left_pwm); // 失效后速度积分已清空。

    for (int fault = 0; fault < 5; ++fault)
    {
        Controller invalid(config);
        invalid.step(fresh(now), now);
        auto time = now + 5000000;
        in = fresh(time);
        if (fault == 0) in.deviation_px = std::numeric_limits<double>::quiet_NaN();
        if (fault == 1) in.imu_ns -= 50000001;
        if (fault == 2) in.left_mps = std::numeric_limits<double>::quiet_NaN();
        if (fault == 3) in.vision_ns = time + 1;
        if (fault == 4) { time += 50000000; in = fresh(time); }
        out = invalid.step(in, time);
        assert(out.status != Status::Ready && out.left_pwm == 0 && out.right_pwm == 0);
    }
    assert(!c.configure_speed(900, 0.3)); // 旧PWM数值不能作为米/秒目标。
    assert(c.configure_speed(0.3, 0.3, 3, 5000, 5000));
    assert(c.configure_speed(0.3, 0.3, 3, 7000, 7000));
    assert(!c.configure_speed(0.3, 0.3, 3, 7001, 7000));
    assert(!c.configure_speed(0.3, 0.3, 3, 7000, 7001));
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
    assert(remote.fault(now + 60000001));
    assert(left == 0 && right == 0 && remote.heartbeat());
    remote.stop();
    // 负PWM也必须经过启用门控，传感器失效或停车后立即清零且不自动恢复。
    RemoteSession braking_remote(config, true, [&](int l, int r) { left = l; right = r; });
    in = fresh(now); in.left_mps = in.right_mps = 0.6;
    braking_remote.step(in, now);
    assert(left == 0 && right == 0);
    assert(!braking_remote.arm(now) && !braking_remote.heartbeat());
    in = fresh(now + 5000000); in.left_mps = in.right_mps = 0.6;
    braking_remote.step(in, now + 5000000);
    assert(left < 0 && right < 0);
    in.imu_valid = false;
    braking_remote.step(in, now + 10000000);
    assert(left == 0 && right == 0);
    braking_remote.step(fresh(now + 15000000), now + 15000000);
    assert(left == 0 && right == 0 && braking_remote.heartbeat());
    braking_remote.stop();
    RemoteSession check(config, false, [&](int l, int r) { left = l; right = r; });
    check.step(fresh(now), now);
    assert(!check.arm(now) && !check.heartbeat());
    check.step(fresh(now + 5000000), now + 5000000);
    assert(left == 0 && right == 0);
    in = fresh(now + 10000000); in.left_mps = in.right_mps = 0.6;
    check.step(in, now + 10000000);
    assert(left == 0 && right == 0); // 只联调模式也不得泄漏反向制动PWM。
    // 按键停车：正反两轮均只施加制动力；单轮停转不等于整车停稳。
    RemoteSession stopping(config, true, [&](int l, int r) { left = l; right = r; });
    in = fresh(now); in.left_mps = 0.6; in.right_mps = -0.4;
    stopping.step(in, now);
    assert(!stopping.arm_manual(500, 700));
    assert(!stopping.manual_drive(400, -400, now));
    assert(!stopping.quick_stop(now));
    assert(stopping.motor_state(now).mode == MotorMode::Stopping);
    assert(stopping.arm(now)); // 启动请求不得打断制动。
    assert(stopping.arm_manual(500, 700));
    assert(stopping.speed_test(now, 0.3, config.speed));
    assert(stopping.manual_drive(400, 400, now));
    for (int i = 1; i <= 15; ++i)
    {
        const auto t = now + i * 5000000ULL;
        in = fresh(t); in.vision_valid = false;
        in.left_mps = i < 4 ? 0.6 : 0;
        in.right_mps = i < 5 ? -0.4 : 0.02;
        out = stopping.step(in, t);
        assert(left <= 0 && right >= 0 && std::abs(left) <= 500 && std::abs(right) <= 700);
        assert(out.left_target_mps == 0 && out.right_target_mps == 0 && out.turn_mps == 0);
        if (i < 15) assert(stopping.motor_state(t).mode == MotorMode::Stopping);
    }
    assert(stopping.motor_state(now + 75000000).mode == MotorMode::Stopped && left == 0 && right == 0);
    stopping.step(fresh(now + 80000000), now + 80000000);
    assert(left == 0 && right == 0 && stopping.heartbeat()); // 不自动恢复。
    for (int failure = 0; failure < 6; ++failure)
    {
        RemoteSession brake_fault(config, failure != 5, [&](int l, int r) { left = l; right = r; });
        in = fresh(now); brake_fault.step(in, now);
        assert(!brake_fault.arm_manual(500, 700) && !brake_fault.quick_stop(now));
        for (int i = 1; i <= 200; ++i)
        {
            auto t = now + i * 5000000ULL;
            in = fresh(t); in.left_mps = in.right_mps = 0.6;
            if (failure == 0) in.left_mps = std::numeric_limits<double>::quiet_NaN();
            if (failure == 1) in.imu_valid = false;
            if (failure == 2) { brake_fault.step(in, t, false); break; }
            if (failure == 3) { assert(brake_fault.fault(now + 50000001)); break; }
            assert(!brake_fault.quick_stop(t)); // 重复请求不延长截止。
            brake_fault.step(in, t);
            if (failure < 2) break;
            if (failure == 5) assert(left == 0 && right == 0);
        }
        assert(brake_fault.motor_state(now + kStopTimeoutNs).mode == MotorMode::Stopped);
        assert(left == 0 && right == 0 && brake_fault.fault(now + kStopTimeoutNs));
    }
    std::cout << "PASS：双轮速度闭环、零目标/双向超速制动、720度/秒限幅、负载及失效门控。\n";
}
