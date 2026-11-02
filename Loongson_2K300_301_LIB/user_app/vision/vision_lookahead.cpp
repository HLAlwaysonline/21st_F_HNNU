#include "vision_lookahead.hpp"

#include <algorithm>
#include <cstdlib>

namespace vision
{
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
    int top_y)
{
    if (!start.valid || binary.size() != cv::Size(kCameraWidth, kCameraHeight) ||
        start.y <= kLookaheadNearY || top_y > kLookaheadFarY || !valid_debug_config(config, binary.rows))
    {
        target_y_ = kLookaheadNearY;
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
    // 方向越横向，目标越近；远端缺失先退到61。只有行号有记忆，不缓存旧偏差/路径。
    const int desired = far_x >= 0 && near_x >= 0 ?
        kLookaheadFarY + std::min(kLookaheadNearY-kLookaheadFarY, std::abs(far_x-near_x)) :
        kLookaheadNearY;
    target_y_ = std::max(desired, target_y_ - 1); // 靠近立即生效，恢复远看每帧最多1行。
    const auto previous = tracker;
    const auto select = [&] {
        DebugConfig selected = config;
        selected.lookahead = start.y - target_y_;
        cross = tracker.update(binary, start, left.path, right.path, observed,
            cross_entry_corner(left.path, left.corners, left.types),
            cross_entry_corner(right.path, right.corners, right.types),
            selected, RingPhase::Normal, frame, timestamp_ms, top_y);
        return select_guidance_path(binary, start, observed, cross, left, right,
            image_to_ground, ground_to_image, selected, frame, timestamp_ms, top_y);
    };
    auto result = select();
    if (!result.result.valid && target_y_ < kLookaheadNearY)
    {
        target_y_ = kLookaheadNearY;
        tracker = previous; // 同帧回退时，从帧前状态按实际目标重算，不累计两次出口确认。
        // 必须重新经过原有十字、未知拐点和白色通道门控，不能只对旧中线重新采样。
        result = select();
    }
    return result;
}
}
