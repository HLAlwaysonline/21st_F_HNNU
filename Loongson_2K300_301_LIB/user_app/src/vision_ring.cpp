#include "vision_ring.hpp"

#include <cmath>

namespace vision
{
namespace
{
bool consistent(const RingBoundaryEvidence& b)
{
    return b.samples <= 2401 &&
        b.invalid_samples >= 0 && b.invalid_samples <= 1200 &&
        b.corners <= b.samples && std::isfinite(b.turn_sum_deg) &&
        b.turn_sum_deg >= 0 && b.turn_sum_deg <= 180.0f * b.samples &&
        (b.corners == 0 || b.first_corner == CornerType::Lower ||
         b.first_corner == CornerType::Upper || b.first_corner == CornerType::Unknown);
}
bool usable(const RingBoundaryEvidence& b)
{
    return b.samples >= 25 && consistent(b);
}
bool ordinary(const RingObservation& o)
{
    return o.left.corners == 0 && o.right.corners == 0 &&
        o.left.invalid_samples == 0 && o.right.invalid_samples == 0 &&
        o.left.turn_sum_deg < 100 && o.right.turn_sum_deg < 100;
}
}

int ring_reference_code(const RingStatus& status)
{
    if (status.phase == RingPhase::Normal || status.phase == RingPhase::Fault)
        return static_cast<int>(status.phase);
    return static_cast<int>(status.phase) + (status.side == RingSide::Right ? 1 : 0);
}
const char* ring_phase_name(RingPhase phase)
{
    switch (phase)
    {
    case RingPhase::Normal: return "NORMAL";
    case RingPhase::Approach: return "APPROACH";
    case RingPhase::EntryGap: return "ENTRY_GAP";
    case RingPhase::Entering: return "ENTERING";
    case RingPhase::Inside: return "INSIDE";
    case RingPhase::Exiting: return "EXITING";
    case RingPhase::Recovering: return "RECOVERING";
    default: return "FAULT";
    }
}
const char* ring_fault_reason_name(RingFaultReason reason)
{
    switch (reason)
    {
    case RingFaultReason::None: return "NONE";
    case RingFaultReason::FrameGap: return "FRAME_GAP";
    case RingFaultReason::ObservationLost: return "OBS_LOST";
    case RingFaultReason::StageTimeout: return "STAGE_TIMEOUT";
    case RingFaultReason::CornerConflict: return "CORNER_CONFLICT";
    }
    return "UNKNOWN";
}

RingStatus RingTracker::update(const RingObservation& o,
                              std::uint64_t frame, std::uint64_t now)
{
    status_.observation_valid = false;
    // 旧帧、重复帧、时钟回退不能积累确认次数，也不更新新鲜度基准。
    if (initialized_ && (frame <= last_frame_ || now <= last_time_))
    {
        pending_frames_ = 0;
        return status_;
    }
    const bool gap = initialized_ && now - last_time_ > 500;
    if (!initialized_)
    {
        initialized_ = true;
        stage_since_ = last_good_time_ = now;
    }
    last_frame_ = frame;
    last_time_ = now;
    const bool active = status_.phase != RingPhase::Normal &&
                        status_.phase != RingPhase::Fault;
    if (active && (gap || now - last_good_time_ > 500 || now - stage_since_ > 15000))
    {
        // 1/11尚未确认入环，候选失效只撤销候选，不能锁成“已入环故障”。
        // 21以后才拥有环岛路线；此时仍须FAULT，不能用普通单边路径盲穿。
        const bool unconfirmed = status_.phase == RingPhase::Approach ||
                                 status_.phase == RingPhase::EntryGap;
        status_.phase = unconfirmed ? RingPhase::Normal : RingPhase::Fault;
        if (unconfirmed) status_.side = RingSide::None;
        status_.fault_reason = unconfirmed ? RingFaultReason::None :
            gap ? RingFaultReason::FrameGap :
            now - last_good_time_ > 500 ? RingFaultReason::ObservationLost : RingFaultReason::StageTimeout;
        stage_since_ = now;
        pending_frames_ = 0;
    }
    const auto& inner = status_.side == RingSide::Right ? o.right : o.left;
    const auto& outer = status_.side == RingSide::Right ? o.left : o.right;
    // 仅已确认候选的内侧缺口：原始I证据、短可靠前缀、外侧完整且平直。
    // 不能把任意少点/无角当作缺口；也不把它当作入环上角或普通双边观测。
    const bool inner_gap = (status_.phase == RingPhase::Approach ||
                           status_.phase == RingPhase::EntryGap) &&
        status_.side != RingSide::None && consistent(inner) &&
        inner.samples < 25 && inner.corners == 0 && inner.invalid_samples > 5 &&
        usable(outer) && outer.corners == 0 && outer.invalid_samples == 0 &&
        outer.turn_sum_deg < 100;
    if (!o.start_valid || ((!usable(o.left) || !usable(o.right)) && !inner_gap))
    {
        pending_frames_ = 0;
        return status_;
    }
    status_.observation_valid = true;
    last_good_time_ = now;
    if (gap) pending_frames_ = 0;

    RingPhase next = status_.phase;
    RingSide side = status_.side;
    const bool both_empty = o.left.corners == 0 && o.right.corners == 0 &&
        o.left.invalid_samples == 0 && o.right.invalid_samples == 0;
    // ponytail: 当前为图像转角诊断门限，并非参考IPM采样数值的等价移植。
    // 动力接入前须用带状态的实车录像校验，不凭该状态宣称路径可用。
    switch (status_.phase)
    {
    case RingPhase::Normal:
        // 两侧同时有拐点优先留给十字核验；不抢占为单侧环岛。
        if (now - stage_since_ < 1000 ||
            (o.left.corners > 0 && o.right.corners > 0)) break;
        for (const RingSide candidate : {RingSide::Left, RingSide::Right})
        {
            const auto& a = candidate == RingSide::Left ? o.left : o.right;
            const auto& b = candidate == RingSide::Left ? o.right : o.left;
            if (a.corners == 0 || b.corners != 0 || b.turn_sum_deg >= 100) continue;
            if (a.first_corner == CornerType::Lower &&
                a.invalid_samples + b.invalid_samples > 5)
                next = RingPhase::Approach;
            else if (a.first_corner == CornerType::Upper && b.invalid_samples == 0)
                next = RingPhase::Entering;
            else continue;
            side = candidate;
            break;
        }
        break;
    case RingPhase::Approach:
        if (both_empty || inner_gap) next = RingPhase::EntryGap;
        else if (outer.corners > 0) next = RingPhase::Normal;
        break;
    case RingPhase::EntryGap:
        if (inner.corners > 0 && inner.first_corner == CornerType::Upper &&
            outer.corners == 0 && outer.invalid_samples == 0)
            next = RingPhase::Entering;
        // 11/12还未入环：双侧角、外侧上角等矛盾证据先等待，不锁成已入环故障。
        // 参考11->2/12->1；本工程额外要求旧内侧完整平直，连续确认后才改判候选。
        else if (outer.corners > 0 && outer.first_corner == CornerType::Lower &&
                 inner.corners == 0 && inner.invalid_samples == 0 && inner.turn_sum_deg < 100)
        {
            next = RingPhase::Approach;
            side = status_.side == RingSide::Left ? RingSide::Right : RingSide::Left;
        }
        else if (ordinary(o)) next = RingPhase::Normal; // 支路候选消失且普通道路持续恢复
        break;
    case RingPhase::Entering:
        if (both_empty) next = RingPhase::Inside;
        break;
    case RingPhase::Inside:
        if (inner.corners == 0 && inner.invalid_samples == 0 &&
            outer.corners > 0 && outer.first_corner == CornerType::Lower)
            next = RingPhase::Exiting;
        break;
    case RingPhase::Exiting:
        if (inner.corners > 0 && inner.first_corner == CornerType::Upper &&
            outer.corners == 0 && outer.invalid_samples == 0)
            next = RingPhase::Recovering;
        break;
    case RingPhase::Recovering:
    case RingPhase::Fault:
        // 真正看清普通双边道路后恢复；不能把丢线当作“拐点消失”。
        if (ordinary(o)) next = RingPhase::Normal;
        break;
    }
    if (next == status_.phase)
    {
        pending_frames_ = 0;
        return status_;
    }
    if (pending_frames_ == 0 || next != pending_phase_ || side != pending_side_)
    {
        pending_phase_ = next;
        pending_side_ = side;
        pending_frames_ = 0;
        pending_since_ = now;
    }
    if (pending_frames_ < 6) ++pending_frames_;
    const bool recovery = status_.phase == RingPhase::Fault ||
        (status_.phase == RingPhase::EntryGap && next == RingPhase::Normal);
    const bool longer = status_.phase == RingPhase::Entering ||
                        status_.phase == RingPhase::Recovering || recovery;
    if (pending_frames_ >= (longer ? 6u : 3u) &&
        now - pending_since_ >= (recovery ? 500u : longer ? 150u : 80u))
    {
        status_.phase = next;
        status_.side = next == RingPhase::Normal ? RingSide::None : side;
        status_.fault_reason = RingFaultReason::None; // 成功转移均为非故障阶段；超时FAULT在入口处理
        stage_since_ = now;
        pending_frames_ = 0;
    }
    return status_;
}
}
