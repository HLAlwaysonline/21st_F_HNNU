#include "cruise_control.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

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
    Config config; config.gyro_z_sign = 1; config.speed.ki = 0;
    constexpr std::uint64_t start = 1000000000, tick = 5000000, timeout = 500000000;
    Controller controller(config);
    assert(controller.step(sample(start, false), start).status == Status::BadVision);
    for (bool camera_stalled : {false, true})
    {
        controller.reset();
        auto first = sample(start); first.deviation_px = 10;
        assert(controller.step(first, start).status == Status::Ready);
        double previous = config.target_mps;
        for (std::uint64_t elapsed = tick; elapsed < timeout; elapsed += tick)
        {
            auto input = sample(start + elapsed, camera_stalled);
            if (camera_stalled) input.vision_ns = start;
            input.deviation_px = -20; // 重复旧帧/无效结果不得替换最后有效偏差。
            input.gyro_z_dps = 3;
            const auto out = controller.step(input, start + elapsed);
            assert(out.target_yaw_dps == 20 && out.measured_yaw_dps == 3);
            if (!camera_stalled || elapsed > 100000000)
            {
                assert(out.status == Status::VisionGrace);
                assert(out.vision_loss_deadline_ns == start + timeout);
                assert(out.target_mps > 0 && out.target_mps <= previous);
                assert(out.max_turn_mps == config.max_turn_mps);
                previous = out.target_mps;
            }
        }
        auto input = sample(start + timeout, camera_stalled);
        if (camera_stalled) input.vision_ns = start;
        const auto out = controller.step(input, start + timeout);
        assert(out.status == Status::BadVision && out.left_pwm == 0 && out.right_pwm == 0);
    }

    controller.reset(); controller.step(sample(start), start);
    assert(controller.step(sample(start + tick, false), start + tick).status == Status::VisionGrace);
    assert(controller.step(sample(start + 2*tick), start + 2*tick).status == Status::Ready);
    const auto next = controller.step(sample(start + 3*tick, false), start + 3*tick);
    assert(next.vision_loss_deadline_ns == start + 2*tick + timeout);
    // 预测带有当前图像时间戳和有效偏差，也必须是缓降而非新的可靠识别。
    {
        Controller predicted(config);
        auto alone = sample(start); alone.vision_predicted = true;
        assert(predicted.step(alone, start).status == Status::BadVision); // 预测不能冷启动。
        auto real = sample(start); real.deviation_px = 10;
        assert(predicted.step(real, start).status == Status::Ready);
        for (std::uint64_t elapsed = tick; elapsed <= timeout; elapsed += tick)
        {
            auto input = sample(start + elapsed); input.vision_predicted = true;
            input.deviation_px = 15;
            const auto out = predicted.step(input, start + elapsed);
            if (elapsed < timeout)
            {
                assert(out.status == Status::VisionGrace && out.target_yaw_dps == 30);
                assert(out.vision_loss_deadline_ns == start + timeout);
                assert(out.target_mps <= config.target_mps && out.max_turn_mps == config.max_turn_mps);
            }
            else assert(out.status == Status::BadVision && out.left_pwm == 0 && out.right_pwm == 0);
        }
    }
    // 缓降不削弱左右转向：接近截止仍能打满原差速，内轮允许反转。
    for(int side:{-1,1}) for(bool predicted:{false,true})
    {
        Controller turning(config); auto real=sample(start); real.deviation_px=side*100;
        turning.step(real,start);
        for(std::uint64_t elapsed=tick;elapsed<timeout;elapsed+=tick)
        {
            auto input=sample(start+elapsed,predicted); input.vision_predicted=predicted;
            input.deviation_px=side*100;
            const auto out=turning.step(input,start+elapsed);
            assert(out.status==Status::VisionGrace && out.max_turn_mps==config.max_turn_mps);
            assert(std::abs(out.turn_mps-side*config.max_turn_mps)<1e-12);
            assert(std::abs(out.left_target_mps-out.right_target_mps-2*out.turn_mps)<1e-12);
            if(elapsed==timeout-tick) assert(out.target_mps<0.01 &&
                (side>0?out.right_target_mps:out.left_target_mps)<0);
        }
        const auto stopped=turning.step(sample(start+timeout,false),start+timeout);
        assert(stopped.status==Status::BadVision && !stopped.left_pwm && !stopped.right_pwm);
    }
    {
        Controller predicted(config); auto real=sample(start); real.deviation_px=10;
        predicted.step(real,start);
        auto in=sample(start+tick); in.vision_predicted=true; in.deviation_px=15;
        assert(predicted.step(in,start+tick).target_yaw_dps==30);
        in.imu_ns=start+2*tick; in.deviation_px=-20; // 同一预测帧不能改写其历史值。
        assert(predicted.step(in,start+2*tick).target_yaw_dps==30);
        in.vision_ns=start; in.imu_ns=start+3*tick;
        assert(predicted.step(in,start+3*tick).target_yaw_dps==20);
    }
    // 丢线和停帧相互切换、旧帧重新声称有效，都不能刷新500ms期限。
    auto old = sample(start + 4*tick); old.vision_ns = start + 2*tick;
    assert(controller.step(old, start + 4*tick).vision_loss_deadline_ns == next.vision_loss_deadline_ns);

    // 延迟到达、但仍在500ms以内的新有效画面也采用其偏差，不能丢弃更新。
    controller.reset(); controller.step(sample(start), start);
    for (std::uint64_t elapsed = tick; elapsed <= 300000000; elapsed += tick)
        controller.step(sample(start + elapsed, false), start + elapsed);
    auto delayed = sample(start + 200000000); delayed.imu_ns = start + 305000000;
    delayed.deviation_px = 15;
    auto held = controller.step(delayed, start + 305000000);
    assert(held.status == Status::VisionGrace && held.target_yaw_dps == 30);
    assert(held.vision_loss_deadline_ns == start + 700000000);
    controller.reset(); controller.step(sample(start), start);
    for (std::uint64_t elapsed = tick; elapsed < timeout; elapsed += tick)
        controller.step(sample(start + elapsed, false), start + elapsed);
    held = controller.step(sample(start + timeout + 1), start + timeout + 1);
    assert(held.status == Status::BadVision && held.left_pwm == 0); // 不能被超时后的新帧绕过。

    Config derivative = config; derivative.turn = {0, 0, 0.05};
    Controller pd(derivative); pd.step(sample(start), start);
    auto turning = sample(start + tick); turning.deviation_px = 10;
    assert(pd.step(turning, start + tick).turn_mps > 0);
    assert(pd.step(sample(start + 2*tick, false), start + 2*tick).turn_mps == 0);
    turning = sample(start + 3*tick); turning.deviation_px = 20;
    assert(pd.step(turning, start + 3*tick).turn_mps == 0);

    for (int fault = 0; fault < 5; ++fault)
    {
        controller.reset(); controller.step(sample(start), start);
        auto input = sample(start + tick, false);
        if (fault == 0) input.vision_ns = start + tick + 1;
        if (fault == 1) input.imu_ns -= 50000001;
        if (fault == 2) input.left_mps = 8;
        if (fault == 3) input.deviation_px = std::numeric_limits<double>::quiet_NaN();
        const auto out = controller.step(input, fault == 4 ? start + 50000001 : start + tick);
        assert(out.status != Status::VisionGrace && out.left_pwm == 0 && out.right_pwm == 0);
    }

    int left = 0, right = 0;
    RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
    session.step(sample(start), start);
    assert(session.arm(start) == nullptr); // 不需要网络心跳。
    session.step(sample(start + tick), start + tick);
    const auto last_valid = start + tick;
    for (std::uint64_t elapsed = tick; elapsed < timeout; elapsed += tick)
    {
        auto input = sample(last_valid + elapsed, false);
        if (elapsed > 100000000) input.vision_ns = 0;
        const auto out = session.step(input, last_valid + elapsed);
        assert(out.status == Status::VisionGrace && out.target_mps > 0);
        assert(session.fault(last_valid + elapsed) == nullptr);
    }
    assert(session.fault(last_valid + timeout) != nullptr && left == 0 && right == 0);
    session.step(sample(last_valid + timeout + tick), last_valid + timeout + tick);
    assert(left == 0 && right == 0 && session.heartbeat() != nullptr);
    assert(session.arm(last_valid + timeout + tick) == nullptr);
    session.step(sample(last_valid + timeout + 2*tick), last_valid + timeout + 2*tick);
    assert(left > 0 && right > 0);
    session.stop(); assert(left == 0 && right == 0);
    {
        RemoteSession predicted(config,true,[&](int l,int r){left=l;right=r;});
        predicted.step(sample(start),start); assert(predicted.arm(start)==nullptr);
        auto trusted=sample(start); trusted.imu_ns=start+tick;
        predicted.step(trusted,start+tick); // ARM重置控制器后先消费可靠图像，不能用预测冷启动。
        for(std::uint64_t elapsed=2*tick;elapsed<timeout;elapsed+=tick) {
            auto in=sample(start+elapsed); in.vision_predicted=true; in.deviation_px=15;
            const auto out=predicted.step(in,start+elapsed);
            assert(out.status==Status::VisionGrace && out.vision_loss_deadline_ns==start+timeout);
            assert(predicted.fault(start+elapsed)==nullptr);
        }
        assert(predicted.fault(start+timeout)!=nullptr && left==0 && right==0);
        predicted.step(sample(start+timeout+tick),start+timeout+tick);
        assert(left==0 && right==0); // 真实图像恢复也不自动解除已发生的锁停。
    }
    {
        RemoteSession predicted(config,true,[&](int l,int r){left=l;right=r;});
        predicted.step(sample(start),start); assert(predicted.arm(start)==nullptr);
        auto trusted=sample(start); trusted.imu_ns=start+tick; predicted.step(trusted,start+tick);
        auto in=sample(start+2*tick); in.vision_predicted=true;
        assert(predicted.step(in,start+2*tick).status==Status::VisionGrace);
        assert(predicted.arm(start+2*tick)!=nullptr && left==0 && right==0);
    }
    std::cout << "PASS: 500ms deadline, prediction steering/no-rearm/no-refresh, speed ramp and hard-fault guards\n";
}
