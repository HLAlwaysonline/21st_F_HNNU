// Query timestamps may be captured before a concurrent control sample commits.
#include "cruise_control.hpp"
#include <cassert>
#include <cstring>
#include <iostream>

namespace {
constexpr std::uint64_t tick = 1000000000ULL;
cruise::Input sample(std::uint64_t now) {
    cruise::Input in;
    in.vision_valid = in.imu_valid = true;
    in.vision_ns = in.imu_ns = now;
    return in;
}
}
int main() {
    cruise::Config c; c.gyro_z_sign = -1;
    int left = 0, right = 0;
    cruise::RemoteSession s(c, true, [&](int l, int r) { left = l; right = r; });
    const auto before_lock = tick - 10000; // 10us before the latest committed sample.
    s.step(sample(tick), tick);
    assert(s.motor_state(before_lock).control_age_ms == 0);
    assert(s.motor_state(before_lock).yaw_valid);
    assert(!s.arm(before_lock));
    s.stop();
    assert(!s.speed_test(before_lock, 0.6, {900, 4000, 0}));
    s.step(sample(tick + 5000000), tick + 5000000);
    assert(!s.fault(tick + 4990000));
    assert(left > 0 && right > 0);
    assert(!s.quick_stop(tick + 4990000));
    s.stop();
    s.step(sample(tick + 10000000), tick + 10000000);
    assert(!s.yaw_test(tick + 9990000, 0, 3, 0, c));
    s.stop();
    assert(!s.speed_test(tick + 9990000, 0.6, {900, 4000, 0}));
    const char* error = s.fault(tick + 10000000 + cruise::kControlSampleTimeoutNs + 1);
    assert(error && std::strcmp(error, "period") == 0);
    assert(!left && !right); // Real >50ms timeout still removes power.
    assert(s.speed_test(tick + 10000000 + cruise::kControlSampleTimeoutNs + 1, 0.6, {900, 4000, 0}));
    auto in = sample(tick + 15000000);
    in.imu_ns += 1000000; // An actually future sensor stamp remains invalid.
    s.step(in, tick + 15000000);
    assert(s.arm(tick + 14990000));
    assert(!left && !right);
    std::cout << "PASS: lock-time ordering, fresh startup, telemetry and unchanged timeout/sensor gates\n";
}
