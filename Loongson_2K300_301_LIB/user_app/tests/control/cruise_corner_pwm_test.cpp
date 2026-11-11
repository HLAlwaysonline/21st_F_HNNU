#include "cruise_control.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

namespace {
cruise::Input sample(std::uint64_t now, double dev, double gyro) {
    cruise::Input in;
    in.vision_valid = in.imu_valid = true;
    in.vision_ns = in.imu_ns = now;
    in.deviation_px = dev; in.gyro_z_dps = gyro;
    return in;
}
}
int main() {
    cruise::Config c;
    c.gyro_z_sign = 1; c.target_mps = 2; c.max_turn_mps = 2;
    c.vision_gain = 1; c.turn = {20, 0, 0}; c.speed = {100, 0, 0};
    const std::uint64_t start = 1000000000;
    // Equal yaw errors produce the same underlying PID output: 280/120 or 120/280.
    for (int sign : {-1, 1}) {
        cruise::Controller controller(c);
        for (int i = 0; i < 20; ++i) {
            auto now = start + i * 5000000ULL;
            auto out = controller.step(sample(now, sign * 36, -4 * sign), now);
            assert(out.status == cruise::Status::Ready);
            assert(out.left_pwm == (sign > 0 ? 280 : -1880));
            assert(out.right_pwm == (sign > 0 ? -1880 : 280));
        } // The 2000 offset must not accumulate on successive 5 ms samples.
        auto now = start + 100000000;
        auto out = controller.step(sample(now, sign * 35, -5 * sign), now);
        assert(out.left_pwm == (sign > 0 ? 280 : 120));
        assert(out.right_pwm == (sign > 0 ? 120 : 280));
        // Gyro correction may reverse steering; inner wheel follows the actual differential target.
        controller.reset();
        out = controller.step(sample(start, sign * 36, sign * 76), start);
        assert(out.left_pwm == (sign > 0 ? -1880 : 280));
        assert(out.right_pwm == (sign > 0 ? 280 : -1880));
    }
    c.left_limit = 500; c.right_limit = 700;
    for (int sign : {-1, 1}) {
        cruise::Controller controller(c);
        auto out = controller.step(sample(start, sign * 36, -4 * sign), start);
        assert(out.left_pwm == (sign > 0 ? 280 : -500));
        assert(out.right_pwm == (sign > 0 ? -700 : 280));
        assert(out.left_at_limit == (sign < 0));
        assert(out.right_at_limit == (sign > 0));
    }
    c.left_limit = c.right_limit = 7000;
    cruise::Controller controller(c);
    auto in = sample(start, 36, 36); // No differential -> no inner wheel.
    auto out = controller.step(in, start);
    assert(out.left_pwm == 200 && out.right_pwm == 200);
    controller.reset();
    in = sample(start, 36, -4); in.imu_valid = false;
    out = controller.step(in, start);
    assert(out.left_pwm == 0 && out.right_pwm == 0);
    // Diagnostic speed/yaw paths and controlled braking must not acquire visual PWM compensation.
    assert(controller.configure_speed_test(2, {100, 0, 0}, 7000, 7000, .8));
    controller.reset(); in = sample(start, 100, 0);
    out = controller.speed_test_step(in, start);
    assert(out.left_pwm == 280 && out.right_pwm == 120);
    assert(controller.configure_yaw_test(40, 20, 0));
    controller.reset(); out = controller.yaw_test_step(in, start);
    assert(out.left_pwm == 80 && out.right_pwm == -80);
    controller.reset(); in.left_mps = in.right_mps = .5;
    out = controller.brake_step(in, start, 7000, 7000);
    assert(out.left_pwm == -50 && out.right_pwm == -50);
    std::cout << "PASS: inner-wheel offset, threshold, no accumulation, reversal, limits and stop/test isolation.\n";
}
