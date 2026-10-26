// 确定性传感器输入检查，不接硬件、不推断车辆转向精度。
#include "cruise_control.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <iostream>

int main()
{
    for (int sign : {1, -1})
    {
        cruise::Config config; config.gyro_z_sign = sign;
        config.schedule.enabled = true; config.schedule.kp_high = 100;
        config.speed = {1000, 0, 0};
        int left = 0, right = 0;
        cruise::RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
        cruise::Input input; input.imu_valid = true;
        input.deviation_px = std::numeric_limits<double>::quiet_NaN();
        std::uint64_t now = 1000000000; input.imu_ns = now;
        session.step(input, now);
        assert(!session.angle_test(now, 0, 3, 0, 2, 20, config));
        const auto tick = [&](double rate, std::uint64_t dt = 5000000) {
            input.gyro_z_dps = rate * sign; input.imu_ns = now += dt;
            return session.step(input, now);
        };
        for (int i = 0; i < 120; ++i)
        {
            auto out = tick(0);
            assert(out.angle_valid && out.angle_deg == 0 && out.target_yaw_dps == 0);
            assert(session.motor_state(now).mode == cruise::MotorMode::YawTest); // 到位也不退出。
        }
        for (int i = 0; i < 100; ++i) tick(20);
        auto out = tick(0); // 20度/秒，两个半拍斜坡，总计10度扰动。
        assert(std::abs(out.angle_deg - 10) < 1e-9);
        for (int i = 0; i < 100; ++i) out = tick(0);
        assert(std::abs(out.angle_deg - 10) < 1e-9 && out.target_angle_deg == 0);
        assert(std::abs(out.target_yaw_dps + 20) < 1e-8 && left < 0 && right > 0);
        assert(out.target_mps == 0 && out.turn_kp == 3);
        assert(session.angle_test(now, 0, 3, 0, 2, 20, config)); // 运行中不能重新归零。
        assert(session.yaw_test(now, 0, 3, 0, config));
        for (int i = 0; i < 100; ++i) tick(-20);
        out = tick(0);
        assert(std::abs(out.angle_deg) < 1e-9 && std::abs(out.target_yaw_dps) < 1e-8);
        for (int i = 0; i < 200; ++i) out = tick(0);
        assert(out.angle_valid && session.motor_state(now).angle_valid);
        assert(std::abs(out.angle_deg) < 1e-9); // 返回0后继续保持同一个零位。
        session.stop(); assert(left == 0 && right == 0 && !session.motor_state(now).angle_valid);

        tick(20);
        assert(!session.angle_test(now, 0, 3, 0, 1, 20, config));
        out = tick(20, 10000000); assert(std::abs(out.angle_deg - 0.2) < 1e-9);
        out = tick(20, 15000000); assert(std::abs(out.angle_deg - 0.5) < 1e-9);
        session.stop(); tick(0); // 10/15ms实际时间积分，不能硬编码为5ms。

        assert(!session.angle_test(now, 90, 3, 0, 1, 20, config));
        out = tick(0); assert(out.target_yaw_dps == 20);
        for (int i = 0; i < 400; ++i) out = tick(40);
        out = tick(0);
        assert(std::abs(out.angle_deg - 80) < 1e-8);
        assert(std::abs(out.target_yaw_dps - 10) < 1e-8);
        assert(left > 0 && right < 0);
        session.stop(); tick(0);
        assert(!session.angle_test(now, -90, 3, 0, 1, 20, config));
        out = tick(0); assert(out.angle_deg == 0 && out.target_yaw_dps == -20);
        input.imu_valid = false; out = tick(0);
        assert(out.status == cruise::Status::BadImu && !out.angle_valid && left == 0 && right == 0);
        input.imu_valid = true; tick(0);
        assert(!session.angle_test(now, 0, 3, 0, 1, 20, config));
        out = tick(20, 25000000);
        assert(out.status == cruise::Status::BadPeriod && left == 0 && right == 0);
        tick(0);
        assert(session.angle_test(now, 361, 3, 0, 1, 20, config));
        assert(session.angle_test(now, 0, 0, 0, 1, 20, config));
        assert(session.angle_test(now, 0, 3, 0, 0, 20, config));
        assert(session.angle_test(now, 0, 3, 0, 1, 721, config));
        assert(session.angle_test(now, std::numeric_limits<double>::quiet_NaN(), 3, 0, 1, 20, config));
    }
    std::cout << "PASS: 0度扰动后回零目标、不重置零位、转角限速/减速、双方向、无视觉及失效门控\n";
}
