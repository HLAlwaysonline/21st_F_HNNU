// 无硬件：停显后的采样等待、超期拒绝及显式启动；PWM仅写入内存。
#include "cruise_control.hpp"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>

namespace
{
std::uint64_t ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
cruise::Input sample(std::uint64_t time)
{
    cruise::Input in;
    in.vision_valid = in.imu_valid = true;
    in.vision_ns = in.imu_ns = time;
    return in;
}
}
int main()
{
    using namespace std::chrono;
    cruise::Config config; config.gyro_z_sign = -1;
    config.schedule.enabled = true;
    std::atomic<int> left{0}, right{0};
    cruise::RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
    const auto old = ns();
    session.step(sample(old), old);
    // 已有的正常数据早于停显，不可直接放行；等待超时也不启用任何输出。
    const auto stopped_display = ns() + 1;
    assert(!session.wait_for_control_sample(stopped_display, milliseconds(0)));
    const auto started = steady_clock::now();
    assert(!session.wait_for_control_sample(stopped_display, milliseconds(5)));
    assert(steady_clock::now() - started >= milliseconds(5));
    assert(!left && !right);

    auto current = ns();
    auto in = sample(current);
    in.imu_ns = old; // 控制步进发生在停显后，但采样在停显前：仍不放行。
    session.step(in, current);
    assert(!session.wait_for_control_sample(stopped_display, milliseconds(0)));
    current = ns();
    session.step(sample(current), current, false); // 新采样周期超限，仍不放行。
    assert(!session.wait_for_control_sample(stopped_display, milliseconds(0)));

    // 等待释放session锁，采样线程能继续进入step并唤醒启动线程。
    std::promise<void> entered;
    auto waiting = std::async(std::launch::async, [&] {
        entered.set_value();
        return session.wait_for_control_sample(stopped_display, milliseconds(200));
    });
    entered.get_future().wait();
    current = ns();
    session.step(sample(current), current);
    assert(waiting.get());
    assert(!left && !right); // 完成等待也不等于ARM。
    assert(session.motor_state(ns()).mode == cruise::MotorMode::Stopped);

    // 保留原有启用检查：视觉失效仍拒绝，不因“周期正常”而绕过保护。
    current = ns(); in = sample(current); in.vision_valid = false;
    session.step(in, current);
    assert(session.wait_for_control_sample(stopped_display, milliseconds(0)));
    assert(session.arm(ns()) != nullptr);
    assert(!left && !right);
    session.stop();
    current = ns(); session.step(sample(current), current);
    assert(session.arm(ns()) == nullptr);
    session.step(sample(current + 5000000), current + 5000000);
    assert(left > 0 && right > 0); // 正常新采样+显式ARM后才有计算输出。
    session.step(sample(current + 10000000), current + 10000000, false);
    assert(!left && !right); // 运行期间原周期保护仍立即停车。

    // 硬件读取失败应唤醒等待并拒绝，不能等到超时后误启动。
    session.fail("control_io");
    assert(!session.wait_for_control_sample(ns(), milliseconds(200)));
    assert(!left && !right);
    std::cout << "PASS: post-display sampling, bounded wait, zero PWM and original fault gates\n";
}
