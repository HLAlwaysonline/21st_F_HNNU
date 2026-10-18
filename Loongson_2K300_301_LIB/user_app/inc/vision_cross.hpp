#ifndef USER_APP_VISION_CROSS_HPP
#define USER_APP_VISION_CROSS_HPP

#include "vision_ring.hpp"

namespace vision
{
enum class CrossReason : std::uint8_t
{
    NoCorners, BadInput, NoApproach, NoWidening, NoExit, Blocked, Ready, RingActive
};
struct CrossStraightPath
{
    CrossReason reason = CrossReason::NoCorners;
    bool candidate = false;
    int entry_y = -1, exit_y = -1;
    RoadTrace trace; // 本帧入口到出口；中间包含推断边界，不是原始观测
};

// 只接受轮廓上的首个拐点为下拐点；未知/缺失返回(-1,-1)。
cv::Point2f cross_entry_corner(
    const std::vector<cv::Point2f>& path,
    const std::vector<BorderTurn>& corners,
    const std::vector<CornerType>& types);

// 不缓存旧帧：入口方向、双侧展开、连续出口及白色通道均须本帧满足。
// 目前只覆盖两侧入口下拐点仍可观测的十字，不盲补完全无入口的帧。
// 已进入环岛时跳过十字；诊断FAULT不是环岛路径证据，仍须核验本帧十字。
CrossStraightPath recover_cross_straight(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    cv::Point2f left_corner, cv::Point2f right_corner,
    const DebugConfig& config, RingPhase ring_phase, int top_y = 60);

// 目标行尚在入口之前沿用普通输出；进入路口而出口未确认时输出无效。
VisionResult select_cross_result(
    const CrossStraightPath& cross, const RoadTrace& observed,
    const StartLine& start, const DebugConfig& config,
    int image_width, std::uint64_t frame, std::uint64_t timestamp_ms);
const char* cross_reason_name(CrossReason reason);
}
#endif
