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
    assert(out.turn_pwm == 0);
}
}

int main()
{
    using namespace cruise;
    constexpr std::uint64_t start = 1000000000;
    Config config;
    assert(config.turn.kp == 50.0); // 用户明确要求当前KP设为现有最大值。
    assert(config.max_turn_pwm == 2000 && config.turn.kd == 0.0);
    config.turn.kp = 2.4; // 下列历史算例固定输入参数，不依赖默认值。
    config.max_turn_pwm = 200;
    auto input = good_input(start);
    Controller unknown(config);
    assert(unknown.step(input, start).status == Status::UnknownDirection);
    assert_zero(unknown.step(input, start));
    config.gyro_z_sign = 1;
    assert(valid_config(config));
    assert(config.max_pwm == 4000 && config.left_limit == 4000 && config.right_limit == 4000); // 用户指定的新单轮绝对值上限。
    Controller signed_kp(config);
    auto kp_input = good_input(start);
    kp_input.deviation_px = 10;
    assert(signed_kp.configure_pwm(1400, 2000, -150));
    auto kp_out = signed_kp.step(kp_input, start);
    assert(kp_out.left_pwm == -600 && kp_out.right_pwm == 3400 && kp_out.turn_kp == -150);
    assert(signed_kp.configure_pwm(1400, 2000, 150));
    kp_out = signed_kp.step(kp_input, start);
    assert(kp_out.left_pwm == 3400 && kp_out.right_pwm == -600);
    assert(signed_kp.configure_pwm(1400, 2000, 0));
    kp_out = signed_kp.step(kp_input, start);
    assert(kp_out.left_pwm == 1400 && kp_out.right_pwm == 1400);
    Controller pd(config);
    assert(pd.configure_pwm(1400, 150, 2.4, 2500, 2500, 0.05));
    auto pd_input = good_input(start);
    pd_input.deviation_px = 5;
    auto pd_out = pd.step(pd_input, start);
    assert(pd_out.left_pwm == 1424 && pd_out.right_pwm == 1376); // 首拍D为0。
    pd_input = good_input(start + 10000000);
    pd_input.deviation_px = 10;
    pd_out = pd.step(pd_input, start + 10000000);
    assert(pd_out.left_pwm == 1498 && pd_out.right_pwm == 1302); // P48 + D50。
    assert(pd_out.turn_kd == 0.05);
    pd_input = good_input(start + 20000000);
    pd_out = pd.step(pd_input, start + 20000000);
    assert(pd_out.left_pwm == 1300 && pd_out.right_pwm == 1500); // 误差下降，D为负。
    pd_input = good_input(start + 30000000);
    pd_input.deviation_px = 100;
    pd_out = pd.step(pd_input, start + 30000000);
    assert(pd_out.left_pwm == 1550 && pd_out.right_pwm == 1250); // P+D合计仍限幅150。
    pd.reset();
    pd_input = good_input(start + 40000000);
    pd_input.deviation_px = 10;
    pd_out = pd.step(pd_input, start + 40000000);
    assert(pd_out.left_pwm == 1448 && pd_out.right_pwm == 1352); // 重启后不复用D历史。
    for (double kd : {-0.001, 50.001, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()})
        assert(!pd.configure_pwm(1400, 150, 2.4, 2500, 2500, kd));
    Controller independent(config);
    assert(independent.configure_pwm(1400, 5000, 50, 1800, 900));
    auto corner = good_input(start);
    corner.deviation_px = 100;
    const auto independent_out = independent.step(corner, start);
    assert(independent_out.left_pwm == 1800 && independent_out.right_pwm == -900);

    // 足够大的角速度误差允许内轮反向，不能在0处截断；外轮仍受绝对PWM上限保护。
    Config signed_config = config;
    signed_config.max_turn_pwm = 1600;
    Controller signed_turn(signed_config);
    auto reverse_input = good_input(start);
    reverse_input.deviation_px = 100;
    reverse_input.gyro_z_dps = -1000;
    const auto reverse_out = signed_turn.step(reverse_input, start);
    assert(reverse_out.left_pwm == 3000 && reverse_out.right_pwm == -200);
    assert(signed_turn.configure_pwm(1400, 5000, 50)); // 只用于验证反向边界，不是建议实车参数。
    reverse_input.gyro_z_dps = 0;
    auto signed_out = signed_turn.step(reverse_input, start);
    assert(signed_out.left_pwm == 4000 && signed_out.right_pwm == -3100);
    reverse_input.deviation_px = -100;
    reverse_input.vision_ns = reverse_input.imu_ns = start + 5000000;
    signed_out = signed_turn.step(reverse_input, start + 5000000);
    assert(signed_out.left_pwm == -3100 && signed_out.right_pwm == 4000);
    reverse_input.vision_valid = false;
    assert(signed_turn.step(reverse_input, start + 10000000).status == Status::VisionGrace);

    // 直行请求的是目标PWM，不是低速速度环产生的约200PWM；第一拍即为1400。
    Controller straight(config);
    const auto straight_out = straight.step(input, start);
    assert(straight_out.left_pwm == 1400 && straight_out.right_pwm == 1400);

    // 自定义基础PWM碰到上限时不能把差速额度也压成0。
    Config at_cap = config;
    at_cap.target_pwm = at_cap.max_pwm;
    Controller cap_turn(at_cap);
    auto right_turn = good_input(start);
    right_turn.deviation_px = 10;
    const auto cap_out = cap_turn.step(right_turn, start);
    assert(cap_out.left_pwm == 4000 && cap_out.right_pwm == 3952);
    assert(cap_turn.configure_pwm(1500, 400, 2.4));
    right_turn.deviation_px = 100;
    const auto custom_turn = cap_turn.step(right_turn, start);
    assert(custom_turn.target_pwm == 1500 && custom_turn.max_turn_pwm == 400);
    assert(custom_turn.left_pwm == 1716 && custom_turn.right_pwm == 1284);
    assert(cap_turn.configure_pwm(1500, 100, 2.4));
    const auto small_turn = cap_turn.step(right_turn, start);
    assert(small_turn.left_pwm == 1600 && small_turn.right_pwm == 1400);
    assert(!cap_turn.configure_pwm(4001, 100));
    assert(!cap_turn.configure_pwm(1500, 0));
    assert(!cap_turn.configure_pwm(1500, 8001));
    for (double kp : {-150.01, 150.01, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()})
        assert(!cap_turn.configure_pwm(1500, 100, kp));
    const auto unchanged = cap_turn.step(good_input(start + 5000000), start + 5000000);
    assert(unchanged.target_pwm == 1500 && unchanged.max_turn_pwm == 100);
    assert(unchanged.turn_kp == 2.4);
    assert(cap_turn.configure_pwm(1400, 400, 6.5));
    right_turn.deviation_px = 10;
    const auto amplified = cap_turn.step(right_turn, start);
    assert(amplified.left_pwm == 1530 && amplified.right_pwm == 1270 && amplified.turn_kp == 6.5);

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
    assert(out.left_pwm == 1448 && out.right_pwm == 1352);
    input = good_input(start + 5000000);
    input.gyro_z_dps = 30;
    out = controller.step(input, start + 5000000);
    assert(out.turn_pwm < 0 && out.left_pwm < out.right_pwm);
    config.gyro_z_sign = -1;
    Controller reversed(config);
    input.gyro_z_dps = -30;
    out = reversed.step(input, start + 5000000);
    assert(out.measured_yaw_dps == 30 && out.turn_pwm < 0);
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
        assert(reset.status == Status::Ready && reset.left_pwm == 1400 && reset.right_pwm == 1400);
    }

    // 目标PWM不是速度闭环：有限编码器读数不改基础输出；仍检查非数/异常速度。
    Controller fixed_pwm(config);
    for (int n = 0; n < 200; ++n)
    {
        const auto now = start + n * 5000000ULL;
        auto moving = good_input(now);
        moving.left_mps = moving.right_mps = n * 0.005;
        out = fixed_pwm.step(moving, now);
        assert(out.left_pwm == 1400 && out.right_pwm == 1400);
    }
    // 极端偏差、陀螺仪反馈与小数舍入后也不能越界；饱和不累积隐藏转向积分。
    Config limited = config;
    limited.turn.ki = 10;
    Controller saturation(limited);
    std::uint64_t now = start;
    for (int n = 0; n < 2000; ++n)
    {
        now += 5000000;
        input = good_input(now);
        input.deviation_px = 320;
        out = saturation.step(input, now);
        assert(out.left_pwm == 1600 && out.right_pwm == 1200);
    }
    now += 5000000;
    out = saturation.step(good_input(now), now);
    assert(out.left_pwm == 1400 && out.right_pwm == 1400);
    input = good_input(now + 5000000);
    input.deviation_px = -320;
    out = saturation.step(input, input.vision_ns);
    assert(out.left_pwm == 1200 && out.right_pwm == 1600);
    Controller bounds(config);
    for (int n = -320; n <= 320; ++n)
    {
        now += 5000000;
        input = good_input(now);
        input.deviation_px = n + 0.25;
        if (input.deviation_px > 320) input.deviation_px = 320;
        input.gyro_z_dps = n * 0.17;
        out = bounds.step(input, now);
        assert(out.status == Status::Ready);
        assert(out.left_pwm >= 0 && out.left_pwm <= config.max_pwm);
        assert(out.right_pwm >= 0 && out.right_pwm <= config.max_pwm);
        assert(out.left_pwm + out.right_pwm == 2 * config.target_pwm);
    }

    for (int target : {0, -1, 4001})
    {
        Config invalid_target = config;
        invalid_target.target_pwm = target;
        Controller c(invalid_target);
        const auto rejected = c.step(good_input(now), now);
        assert(rejected.status == Status::BadConfig);
        assert_zero(rejected);
    }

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
    RemoteSession signed_remote(config, true, [&](int left, int right) {
        actual_left = left; actual_right = right;
    });
    signed_remote.step(good_input(now), now);
    assert(signed_remote.arm(now, 1400, 3000, 40) == nullptr && signed_remote.heartbeat() == nullptr);
    auto signed_input = good_input(now + 5000000);
    signed_input.deviation_px = 100;
    signed_remote.step(signed_input, now + 5000000);
    assert(actual_left == 4000 && actual_right == -1600);
    signed_remote.stop();
    assert(actual_left == 0 && actual_right == 0 && signed_remote.heartbeat() != nullptr);
    assert(remote.arm(now) == nullptr);
    remote.step(good_input(now + 5000000), now + 5000000);
    assert(actual_left == 0 && actual_right == 0);
    assert(remote.heartbeat() == nullptr);
    remote.step(good_input(now + 10000000), now + 10000000);
    assert(actual_left == 1400 && actual_right == 1400);
    assert(remote.arm(now + 10000000, 4001, 200) != nullptr);
    assert(actual_left == 0 && actual_right == 0 && remote.heartbeat() != nullptr);
    remote.stop();
    assert(actual_left == 0 && actual_right == 0);
    assert(remote.heartbeat() != nullptr); // 停车后迟到的心跳不可重新启用。
    remote.step(good_input(now + 15000000), now + 15000000);
    assert(remote.arm(now + 15000000, 1500, 400) == nullptr && remote.heartbeat() == nullptr);
    remote.step(good_input(now + 20000000), now + 20000000);
    assert(actual_left == 1500 && actual_right == 1500);
    // 控制采集线程卡住时，网络检查也能清零，不必等采集返回。
    assert(remote.fault(now + 45000001) != nullptr);
    assert(actual_left == 0 && actual_right == 0);
    RemoteSession check_only(config, false, [&](int left, int right) {
        actual_left = left; actual_right = right;
    });
    check_only.step(good_input(now), now);
    assert(check_only.arm(now, 1400, 3000, 40) == nullptr && check_only.heartbeat() == nullptr);
    auto check_input = good_input(now + 5000000);
    check_input.deviation_px = 100;
    const auto calculated = check_only.step(check_input, now + 5000000);
    assert(calculated.left_pwm == 4000 && calculated.right_pwm == -1600);
    assert(actual_left == 0 && actual_right == 0);
    check_only.fail("control_io");
    check_only.step(good_input(now + 10000000), now + 10000000);
    assert(check_only.arm(now + 10000000) != nullptr && check_only.heartbeat() != nullptr);
    assert(actual_left == 0 && actual_right == 0);
    // 同一门控独占手动/巡航；手动不依赖视觉配对，控制线程不能覆盖其输出。
    RemoteSession combined(config, true, [&](int left, int right) {
        actual_left = left; actual_right = right;
    });
    assert(combined.arm_manual(1800, 900) == nullptr);
    assert(combined.manual_drive(2500, -2500, now) == nullptr);
    auto state = combined.motor_state(now);
    assert(state.mode == MotorMode::Manual && state.powered);
    assert(state.left_pwm == 1800 && state.right_pwm == -900);
    assert(state.left_limit == 1800 && state.right_limit == 900 && state.age_ms == 0);
    combined.step(Input{}, now + 5000000);
    assert(actual_left == 1800 && actual_right == -900);
    assert(combined.fault(now + 1000000000) == nullptr); // 手动由TCP/相机看门狗保护。
    assert(combined.heartbeat() != nullptr); // 自动心跳不能夺取手动控制权。
    combined.stop();
    assert(actual_left == 0 && actual_right == 0);
    assert(combined.manual_drive(1400, 1400, now) != nullptr);
    combined.step(good_input(now), now);
    assert(combined.arm(now, 1400, 5000, 50, 1800, 900) == nullptr);
    assert(actual_left == 0 && actual_right == 0);
    assert(combined.manual_drive(2500, 2500, now) != nullptr);
    assert(combined.heartbeat() == nullptr);
    combined.step(good_input(now + 5000000), now + 5000000);
    state = combined.motor_state(now + 5000000);
    assert(state.mode == MotorMode::Cruise && state.left_pwm == 1400 && state.right_pwm == 900);
    assert(combined.arm_manual(1200, 1500) == nullptr);
    assert(actual_left == 0 && actual_right == 0);
    for (int invalid_cap : {0, -1, 4001})
    {
        assert(combined.arm_manual(invalid_cap, 900) != nullptr);
        assert(combined.arm_manual(900, invalid_cap) != nullptr);
        assert(!independent.configure_pwm(1400, 5000, 50, invalid_cap, 900));
        assert(!independent.configure_pwm(1400, 5000, 50, 900, invalid_cap));
    }
    assert(actual_left == 0 && actual_right == 0);
    assert(check_only.arm_manual(1800, 900) != nullptr); // fatal硬件故障不能用手动绕开。
    RemoteSession manual_check(config, false, [&](int left, int right) {
        actual_left = left; actual_right = right;
    });
    assert(manual_check.arm_manual(1800, 900) == nullptr);
    assert(manual_check.manual_drive(1500, -1500, now) == nullptr);
    state = manual_check.motor_state(now);
    assert(!state.powered && state.mode == MotorMode::Manual);
    assert(state.left_pwm == 0 && state.right_pwm == 0 && actual_left == 0 && actual_right == 0);
    std::cout << "巡航控制及远程输出门控检查通过。\n";
}
