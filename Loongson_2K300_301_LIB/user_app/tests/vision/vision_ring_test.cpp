#include "vision_ring.hpp"

#include <cassert>
#include <iostream>
#include <limits>

namespace
{
using namespace vision;
RingObservation road()
{
    RingObservation o;
    o.start_valid = true;
    o.left.samples = o.right.samples = 80;
    return o;
}
RingObservation corner(bool left, CornerType type, int lost = 0)
{
    auto o = road();
    auto& b = left ? o.left : o.right;
    b.corners = 1;
    b.first_corner = type;
    b.invalid_samples = lost;
    b.turn_sum_deg = 110;
    return o;
}
struct Run
{
    RingTracker tracker;
    RingStatus status;
    std::uint64_t frame = 0, time = 1000;
    RingStatus step(const RingObservation& o, unsigned count = 1, unsigned dt = 50)
    {
        for (unsigned i = 0; i < count; ++i)
        {
            time += dt;
            status = tracker.update(o, ++frame, time);
        }
        return status;
    }
    Run() { step(road(), 25); }
};
void lap(bool left)
{
    Run run;
    const auto expected = [left](int code) { return code + (left ? 0 : 1); };
    assert(ring_reference_code(run.step(corner(left, CornerType::Lower, 8), 6)) == expected(1));
    assert(ring_reference_code(run.step(road(), 6)) == expected(11));
    assert(ring_reference_code(run.step(corner(left, CornerType::Upper), 6)) == expected(21));
    assert(ring_reference_code(run.step(road(), 6)) == expected(31));
    assert(ring_reference_code(run.step(corner(!left, CornerType::Lower), 6)) == expected(41));
    assert(ring_reference_code(run.step(corner(left, CornerType::Upper), 6)) == expected(61));
    // 丢线/碰边不得冒充普通道路恢复。
    auto clipped = road();
    clipped.left.invalid_samples = 1;
    assert(run.step(clipped, 8).phase == RingPhase::Recovering);
    assert(run.step(road(), 6).phase == RingPhase::Normal);
    assert(run.status.side == RingSide::None);
    // 出环后的冷却期，不立刻被相同拐点重新触发。
    assert(run.step(corner(left, CornerType::Upper), 6).phase == RingPhase::Normal);
}
}

int main()
{
    using namespace vision;
    lap(true);
    lap(false);
    Run run;
    auto cross = corner(true, CornerType::Lower, 8);
    cross.right = cross.left;
    assert(run.step(cross, 50).phase == RingPhase::Normal);
    assert(run.step(corner(true, CornerType::Unknown, 8), 10).phase == RingPhase::Normal);
    for (unsigned i = 0; i < 50; ++i)
        assert(run.step(corner(i % 2 == 0, CornerType::Upper)).phase == RingPhase::Normal);

    // 单帧不会触发；旧序号、旧时间及同帧重复不能凑满确认。
    auto upper = corner(true, CornerType::Upper);
    assert(run.step(upper).phase == RingPhase::Normal);
    for (unsigned i = 0; i < 100; ++i)
    {
        auto status = run.tracker.update(upper, run.frame, run.time);
        assert(!status.observation_valid && status.phase == RingPhase::Normal);
    }
    assert(!run.tracker.update(upper, run.frame + 1, run.time - 1).observation_valid);
    assert(run.step(upper, 3).phase == RingPhase::Entering); // 参考直接21/22入口
    auto no_corner_but_clipped = road();
    no_corner_but_clipped.left.invalid_samples = 8;
    assert(run.step(no_corner_but_clipped, 8).phase == RingPhase::Entering);
    auto missing = road();
    missing.left.samples = 0;
    assert(!run.step(missing).observation_valid);
    assert(run.status.phase == RingPhase::Entering);
    assert(run.step(missing, 12).phase == RingPhase::Fault);
    assert(run.status.fault_reason == RingFaultReason::ObservationLost);
    // 恢复需连续普通道路500ms；仅有“没有拐点”但观测无效不能恢复。
    assert(run.step(missing, 12).phase == RingPhase::Fault);
    assert(run.step(road(), 6).phase == RingPhase::Fault);
    assert(run.step(road(), 5).phase == RingPhase::Normal);
    assert(run.status.fault_reason == RingFaultReason::None);

    Run paused;
    assert(paused.step(upper, 3).phase == RingPhase::Entering);
    assert(paused.step(road(), 1, 501).phase == RingPhase::Fault);
    assert(paused.status.fault_reason == RingFaultReason::FrameGap);
    Run active_timeout;
    assert(active_timeout.step(upper, 3).phase == RingPhase::Entering);
    assert(active_timeout.step(upper, 61, 250).phase == RingPhase::Fault);
    assert(active_timeout.status.fault_reason == RingFaultReason::StageTimeout);
    Run stalled;
    const auto lower = corner(false, CornerType::Lower, 8);
    assert(stalled.step(lower, 3).phase == RingPhase::Approach);
    assert(stalled.step(lower, 61, 250).phase == RingPhase::Normal);
    assert(stalled.status.side == RingSide::None); // 超时不代表已经绕环

    // 候选的外侧也无法观测：500ms之前保留候选，之后撤销并冷却。
    for (const bool left : {true, false})
        for (const bool entry_gap : {false, true})
        {
            Run candidate;
            assert(candidate.step(corner(left, CornerType::Lower, 8), 3).phase == RingPhase::Approach);
            if (entry_gap) assert(candidate.step(road(), 3).phase == RingPhase::EntryGap);
            auto clipped_side = road();
            auto& lost = left ? clipped_side.right : clipped_side.left;
            lost.samples = 0; lost.invalid_samples = 83;
            const auto expected = entry_gap ? RingPhase::EntryGap : RingPhase::Approach;
            assert(candidate.step(clipped_side, 10).phase == expected); // 恰好500ms还不超时
            const auto cancelled = candidate.step(clipped_side);
            assert(cancelled.phase == RingPhase::Normal && cancelled.side == RingSide::None);
            assert(!cancelled.observation_valid); // 不把撤销冒充“已看清道路”
            assert(candidate.step(corner(left, CornerType::Upper), 6).phase == RingPhase::Normal);
            assert(candidate.step(corner(left, CornerType::Upper), 20).phase == RingPhase::Entering);
        }
    Run candidate_gap;
    assert(candidate_gap.step(lower, 3).phase == RingPhase::Approach);
    assert(candidate_gap.step(road(), 1, 501).phase == RingPhase::Normal);
    assert(candidate_gap.status.side == RingSide::None);
    // 录像中的双侧拐点不是已确认入环；不能仅凭外侧有角便长时间锁FAULT。
    for (const bool left : {true, false})
    {
        Run candidate;
        const auto old_side = left ? RingSide::Left : RingSide::Right;
        assert(candidate.step(corner(left, CornerType::Lower, 8), 3).phase == RingPhase::Approach);
        assert(candidate.step(road(), 3).phase == RingPhase::EntryGap);
        auto conflict = corner(left, CornerType::Lower, 84);
        // 明确构造另一侧上角，左右镜像都需等待。
        auto& outer = left ? conflict.right : conflict.left;
        outer.corners = 1; outer.first_corner = CornerType::Upper; outer.turn_sum_deg = 135;
        assert(candidate.step(conflict, 12).phase == RingPhase::EntryGap);
        assert(candidate.status.side == old_side && candidate.status.fault_reason == RingFaultReason::None);
        for (const auto type : {CornerType::Upper, CornerType::Unknown})
            assert(candidate.step(corner(!left, type), 5).phase == RingPhase::EntryGap);
        auto opposite = corner(!left, CornerType::Lower, 8);
        auto& inner = left ? opposite.left : opposite.right;
        inner.invalid_samples = 1;
        assert(candidate.step(opposite, 5).phase == RingPhase::EntryGap);
        inner.invalid_samples = 0; inner.turn_sum_deg = 100;
        assert(candidate.step(opposite, 5).phase == RingPhase::EntryGap);
        inner.turn_sum_deg = 0;
        assert(candidate.step(opposite).phase == RingPhase::EntryGap); // 单帧不改判
        assert(candidate.step(conflict).phase == RingPhase::EntryGap); // 矛盾帧打断确认
        assert(candidate.step(opposite, 2).phase == RingPhase::EntryGap);
        for (int i = 0; i < 10; ++i)
            assert(!candidate.tracker.update(opposite, candidate.frame, candidate.time).observation_valid);
        assert(candidate.step(opposite, 2).phase == RingPhase::EntryGap); // 重复帧不能补确认
        assert(candidate.step(opposite).phase == RingPhase::Approach);
        assert(candidate.status.side == (left ? RingSide::Right : RingSide::Left));
        assert(candidate.status.fault_reason == RingFaultReason::None);
        // 改的是未入环候选，不允许跳过上角直接进入21/22。
        assert(candidate.step(road(), 3).phase == RingPhase::EntryGap);
        assert(candidate.step(corner(!left, CornerType::Upper), 3).phase == RingPhase::Entering);
        assert(candidate.step(corner(left, CornerType::Lower, 8), 5).phase == RingPhase::Entering);
        assert(candidate.status.side == (left ? RingSide::Right : RingSide::Left)); // 真入环不改侧

        Run waiting;
        assert(waiting.step(corner(left, CornerType::Lower, 8), 3).phase == RingPhase::Approach);
        assert(waiting.step(road(), 3).phase == RingPhase::EntryGap);
        assert(waiting.step(conflict, 61, 250).phase == RingPhase::Normal); // 长期无法确认则撤销
        assert(waiting.status.side == RingSide::None);
    }

    // 录像中的已知内侧缺口与外侧失效不同：有I证据且外侧清楚，进入11/12等待。
    for (const bool left : {true, false})
    {
        Run candidate;
        auto gap_observation = road();
        auto& inner = left ? gap_observation.left : gap_observation.right;
        inner.samples = 0; inner.invalid_samples = 83;
        assert(!candidate.step(gap_observation, 12).observation_valid);
        assert(candidate.status.phase == RingPhase::Normal); // 无前置候选不能凭丢线入环
        assert(candidate.step(corner(left, CornerType::Lower, 8), 3).phase == RingPhase::Approach);
        assert(candidate.step(gap_observation, 3).phase == RingPhase::EntryGap);
        assert(candidate.status.observation_valid);
        assert(candidate.step(gap_observation, 30).phase == RingPhase::EntryGap); // 不误判FAULT或21
        assert(candidate.step(corner(left, CornerType::Upper), 3).phase == RingPhase::Entering);
        assert(candidate.status.side == (left ? RingSide::Left : RingSide::Right));
        assert(candidate.step(gap_observation, 12).phase == RingPhase::Fault); // 真入环仍保守
    }
    for (int invalid_kind = 0; invalid_kind < 4; ++invalid_kind)
    {
        Run candidate;
        assert(candidate.step(lower, 3).phase == RingPhase::Approach);
        auto gap_observation = road();
        gap_observation.right.samples = 0; gap_observation.right.invalid_samples = 83;
        if (invalid_kind == 0) gap_observation.right.invalid_samples = 0; // 没有I证据
        if (invalid_kind == 1) gap_observation.left.corners = 1; // 外侧有分支角
        if (invalid_kind == 2) gap_observation.left.invalid_samples = 1; // 外侧也碰边
        if (invalid_kind == 3) gap_observation.right.turn_sum_deg = std::numeric_limits<float>::quiet_NaN();
        assert(!candidate.step(gap_observation).observation_valid);
    }

    // 已确认环岛的各个阶段仍严格失效：不能借撤销候选把FAULT去掉。
    for (const bool left : {true, false})
        for (const auto phase : {RingPhase::Entering, RingPhase::Inside,
                                RingPhase::Exiting, RingPhase::Recovering})
        {
            Run active;
            assert(active.step(corner(left, CornerType::Upper), 3).phase == RingPhase::Entering);
            if (phase != RingPhase::Entering)
                assert(active.step(road(), 6).phase == RingPhase::Inside);
            if (phase == RingPhase::Exiting || phase == RingPhase::Recovering)
                assert(active.step(corner(!left, CornerType::Lower), 3).phase == RingPhase::Exiting);
            if (phase == RingPhase::Recovering)
                assert(active.step(corner(left, CornerType::Upper), 3).phase == RingPhase::Recovering);
            assert(active.step(missing, 12).phase == RingPhase::Fault);
            assert(active.status.side == (left ? RingSide::Left : RingSide::Right));
        }

    Run side_branch;
    assert(side_branch.step(lower, 3).phase == RingPhase::Approach);
    assert(side_branch.step(road(), 3).phase == RingPhase::EntryGap);
    assert(side_branch.step(road(), 11).phase == RingPhase::Normal);
    // 还没进入环岛便恢复普通道路，只撤销候选，不宣称已绕环。

    Run invalid;
    auto bad = upper;
    bad.left.turn_sum_deg = std::numeric_limits<float>::quiet_NaN();
    assert(!invalid.step(bad, 8).observation_valid);
    bad = upper;
    bad.left.invalid_samples = -1;
    assert(!invalid.step(bad).observation_valid);
    bad = upper;
    bad.left.first_corner = CornerType::Invalid;
    assert(!invalid.step(bad).observation_valid);
    bad = upper;
    bad.start_valid = false;
    assert(!invalid.step(bad).observation_valid);
    bad = upper;
    bad.right.samples = 24;
    assert(!invalid.step(bad, 10).observation_valid);
    assert(invalid.status.phase == RingPhase::Normal);

    // 不同采样频率至少经过80ms，不能在120FPS下仅3帧便跳阶段。
    Run fast;
    assert(fast.step(upper, 3, 8).phase == RingPhase::Normal);
    assert(fast.step(upper, 9, 8).phase == RingPhase::Entering);
    std::cout << "PASS: mirrored ring stages, cross rejection, freshness and recovery guards\n";
}
