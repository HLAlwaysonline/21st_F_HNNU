#include "vision_lookahead.hpp"
#include "cruise_control.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>

namespace vision
{
double lookahead_speed_mps(const cruise::MotorState& state)
{
    if (state.mode != cruise::MotorMode::Cruise || state.ring_cruise || state.board_cruise ||
        !std::isfinite(state.target_mps) || state.target_mps <= 2.0 || state.target_mps > 7.0 ||
        state.control_age_ms > cruise::kControlSampleTimeoutNs / 1000000 ||
        !std::isfinite(state.left_mps) || !std::isfinite(state.right_mps) ||
        std::abs(state.left_mps) > 7.0 || std::abs(state.right_mps) > 7.0) return 0.0;
    return std::max(0.0, (state.left_mps + state.right_mps) / 2.0);
}

bool adaptive_lookahead_config(DebugConfig& config)
{
    config.lookahead = kCameraHeight - 1 - config.bottom_skip - kLookaheadNearY;
    return valid_debug_config(config, kCameraHeight);
}

GuidancePath AdaptiveLookahead::select(const cv::Mat& binary, const StartLine& start,
    const RoadTrace& observed, CrossTracker& tracker, CrossStraightPath& cross,
    const GuidanceBorder& left, const GuidanceBorder& right,
    const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
    const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
    int top_y, double forward_mps)
{
    if (!start.valid || binary.size() != cv::Size(kCameraWidth, kCameraHeight) ||
        start.y <= kLookaheadNearY || top_y > kLookaheadFarY || !valid_debug_config(config, binary.rows))
    {
        target_y_ = kLookaheadNearY;
        speed_mps_ = 0.0;
        speed_timestamp_ms_ = 0;
        tracker = {};
        cross = {};
        GuidancePath invalid;
        invalid.result.frame = frame;
        invalid.result.timestamp_ms = timestamp_ms;
        invalid.result.target_y = target_y_;
        invalid.reason = "BAD_INPUT";
        return invalid;
    }
    int far_x = -1, near_x = -1;
    for (const auto p : observed.center)
    {
        if (p.y == kLookaheadFarY) far_x = p.x;
        if (p.y == kLookaheadNearY) near_x = p.x;
    }
    // ponytail: 用原图43～61行中线横移作图像方向启发式，不冒充已标定的地面曲率。
    // 方向越横向，目标越近；远端缺失先退到61。不缓存旧偏差/路径。
    const int shape_y = far_x >= 0 && near_x >= 0 ?
        kLookaheadFarY + std::min(kLookaheadNearY-kLookaheadFarY, std::abs(far_x-near_x)) :
        kLookaheadNearY;
    const int legacy_y = std::max(shape_y, target_y_ - 1);
    if (!std::isfinite(forward_mps) || forward_mps < 0.0 || forward_mps > 7.0)
        forward_mps = 0.0;
    // 缺速/降到基准速度立即恢复原策略；向高速平滑，断帧不沿用旧高速状态。
    if (forward_mps <= kLookaheadSpeedReferenceMps) speed_mps_ = forward_mps;
    else if (speed_timestamp_ms_ && timestamp_ms > speed_timestamp_ms_ &&
             timestamp_ms - speed_timestamp_ms_ <= 500)
    {
        const double dt = timestamp_ms - speed_timestamp_ms_;
        speed_mps_ += dt / (kLookaheadSpeedFilterMs + dt) * (forward_mps - speed_mps_);
    }
    else speed_mps_ = 0.0;
    speed_timestamp_ms_ = timestamp_ms;
    const double extra = std::min(double(kLookaheadSpeedExtraRows),
        std::max(0.0, speed_mps_ - kLookaheadSpeedReferenceMps) * kLookaheadSpeedRowsPerMps);
    const double bend = double(shape_y - kLookaheadFarY) / (kLookaheadNearY - kLookaheadFarY);
    const double far_y = std::max(double(top_y), kLookaheadFarY - extra);
    const int desired = static_cast<int>(std::lround(far_y + (kLookaheadNearY - far_y) * bend));
    target_y_ = std::max(desired, target_y_ - 1); // 靠近立即生效，恢复远看每帧最多1行。
    const auto previous = tracker;
    const auto select = [&](int cross_y) {
        DebugConfig selected = config;
        // 十字识别始终使用原有目标行；候选/已确认十字不受速度外扩影响。
        selected.lookahead = start.y - cross_y;
        cross = tracker.update(binary, start, left.path, right.path, observed,
            cross_entry_corner(left.path, left.corners, left.types),
            cross_entry_corner(right.path, right.corners, right.types),
            selected, RingPhase::Normal, frame, timestamp_ms, top_y);
        if (cross.candidate || cross.phase != CrossPhase::Normal) target_y_ = cross_y;
        selected.lookahead = start.y - target_y_;
        return select_guidance_path(binary, start, observed, cross, left, right,
            image_to_ground, ground_to_image, selected, frame, timestamp_ms, top_y);
    };
    auto result = select(legacy_y);
    if (!result.result.valid && target_y_ < kLookaheadNearY)
    {
        target_y_ = kLookaheadNearY;
        tracker = previous; // 同帧回退时，从帧前状态按实际目标重算，不累计两次出口确认。
        // 必须重新经过原有十字、未知拐点和白色通道门控，不能只对旧中线重新采样。
        result = select(kLookaheadNearY);
    }
    return result;
}
}
