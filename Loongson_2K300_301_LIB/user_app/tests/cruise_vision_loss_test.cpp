#include "cruise_control.hpp"
#include <cassert>
#include <iostream>

namespace
{
cruise::Input sample(std::uint64_t now, bool visible = true)
{
    cruise::Input input;
    input.vision_valid = visible; input.vision_ns = now;
    input.imu_valid = true; input.imu_ns = now;
    return input;
}
}

int main()
{
    using namespace cruise;
    Config config; config.gyro_z_sign = 1;
    constexpr std::uint64_t start = 1000000000, tick = 5000000, grace = 300000000;
    Controller controller(config);
    assert(controller.step(sample(start, false), start).status == Status::BadVision);
    assert(controller.step(sample(start), start).left_pwm == 1400);
    const auto lost = start + tick;
    int previous = 1400;
    for (std::uint64_t elapsed = 0; elapsed < grace; elapsed += tick)
    {
        const auto out = controller.step(sample(lost + elapsed, false), lost + elapsed);
        assert(out.status == Status::VisionGrace);
        assert(out.vision_loss_deadline_ns == lost + grace);
        assert(out.left_pwm > 0 && out.left_pwm <= previous && out.right_pwm == out.left_pwm);
        if (elapsed == grace / 2) assert(out.left_pwm == 700);
        previous = out.left_pwm;
    }
    const auto expired = controller.step(sample(lost + grace, false), lost + grace);
    assert(expired.status == Status::BadVision && expired.left_pwm == 0 && expired.right_pwm == 0);

    // A fresh valid result clears the continuous-loss timer and the old D history.
    controller.reset();
    assert(controller.step(sample(start), start).status == Status::Ready);
    assert(controller.step(sample(lost, false), lost).status == Status::VisionGrace);
    assert(controller.step(sample(lost + tick), lost + tick).left_pwm == 1400);
    const auto next = controller.step(sample(lost + 2 * tick, false), lost + 2 * tick);
    assert(next.vision_loss_deadline_ns == lost + 2 * tick + grace);

    Config derivative = config; derivative.turn = {0, 0, 0.05};
    Controller pd(derivative);
    pd.step(sample(start), start);
    auto turning = sample(lost); turning.deviation_px = 10;
    assert(pd.step(turning, lost).turn_pwm > 0);
    assert(pd.step(sample(lost + tick, false), lost + tick).turn_pwm == 0);
    turning = sample(lost + 2 * tick); turning.deviation_px = 20;
    assert(pd.step(turning, lost + 2 * tick).turn_pwm == 0); // 恢复时不产生D冲击。

    for (int fault = 0; fault < 4; ++fault)
    {
        controller.reset(); controller.step(sample(start), start);
        auto input = sample(lost, false);
        if (fault == 0) input.vision_ns = lost - 100000001;
        if (fault == 1) input.imu_ns = lost - 20000001;
        if (fault == 2) input.left_mps = 8;
        const auto out = controller.step(input, fault == 3 ? lost + 20000001 : lost);
        assert(out.status != Status::VisionGrace && out.left_pwm == 0 && out.right_pwm == 0);
    }

    int left = 0, right = 0;
    RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
    session.step(sample(start), start);
    assert(session.arm(start) == nullptr && session.heartbeat() == nullptr);
    session.step(sample(start + tick), start + tick);
    const auto lost_at = start + 2 * tick;
    for (std::uint64_t elapsed = 0; elapsed < grace; elapsed += tick)
    {
        session.step(sample(lost_at + elapsed, false), lost_at + elapsed);
        assert(session.fault(lost_at + elapsed) == nullptr && left > 0 && right > 0);
    }
    // The network fault check must enforce the same deadline between control ticks.
    assert(session.fault(lost_at + grace) != nullptr && left == 0 && right == 0);
    session.step(sample(lost_at + grace + tick), lost_at + grace + tick);
    assert(left == 0 && right == 0 && session.heartbeat() != nullptr);
    assert(session.arm(lost_at + grace + tick) == nullptr);
    assert(session.heartbeat() == nullptr);
    session.step(sample(lost_at + grace + 2 * tick), lost_at + grace + 2 * tick);
    assert(left == 1400 && right == 1400);
    session.step(sample(lost_at + grace + 3 * tick, false), lost_at + grace + 3 * tick);
    assert(session.arm(lost_at + grace + 3 * tick) != nullptr && left == 0 && right == 0);
    session.stop();
    assert(left == 0 && right == 0);
    std::cout << "PASS: fresh-frame track loss ramps PWM for 300 ms; hard faults and manual rearm retained\n";
}
