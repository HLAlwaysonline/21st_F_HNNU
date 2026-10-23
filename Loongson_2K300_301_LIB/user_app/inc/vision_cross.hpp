#ifndef USER_APP_VISION_CROSS_HPP
#define USER_APP_VISION_CROSS_HPP

#include "vision_ring.hpp"

namespace vision
{
enum class CrossReason : std::uint8_t
{
    NoCorners, BadInput, NoApproach, BadGeometry, NoUpper, Blocked, Ready, RingActive, Ambiguous,
    UpperExtension, ExitRecovery
};
enum class CrossPhase : std::uint8_t { Normal, FourCorners, UpperContinuation, ExitRecovery };
struct CrossCorners
{
    cv::Point2f lower_left{-1, -1}, lower_right{-1, -1};
    cv::Point2f upper_left{-1, -1}, upper_right{-1, -1};
};
struct CrossStraightPath
{
    CrossReason reason = CrossReason::NoCorners;
    CrossPhase phase = CrossPhase::Normal;
    bool candidate = false;
    int entry_y = -1, exit_y = -1;
    CrossCorners corners;
    RoadTrace trace; // 本帧入口到出口；中间包含推断边界，不是原始观测
};

// 只接受轮廓上的首个拐点为下拐点；未知/缺失返回(-1,-1)。
cv::Point2f cross_entry_corner(
    const std::vector<cv::Point2f>& path,
    const std::vector<BorderTurn>& corners,
    const std::vector<CornerType>& types);

// 同侧下角连接上角；近处仍采样原边界，不用入口方向外推代替上角。
// 真实下角可在起始行以下；此时只在同侧有限补线内插，不采样该侧近处轮廓。
CrossStraightPath bridge_cross_corners(
    const cv::Mat& binary, const StartLine& start,
    const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
    const CrossCorners& corners, const DebugConfig& config);

// 从远端闭合白段反向跟踪上角；原图和近处轮廓不改、不缓存旧帧。
// 入环/环内不抢路；出环阶段允许共用此模块，仍须找到本帧四角。
// 所有角点搜索都限制在top_y到起扫行，不搜索跳过的底部区域。
CrossStraightPath recover_cross_straight(
    const cv::Mat& binary, const StartLine& start,
    const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
    cv::Point2f left_corner, cv::Point2f right_corner,
    const DebugConfig& config, RingPhase ring_phase, int top_y = 60);

// 目标行尚在入口之前沿用普通输出；进入路口而出口未确认时输出无效。
VisionResult select_cross_result(
    const CrossStraightPath& cross, const RoadTrace& observed,
    const StartLine& start, const DebugConfig& config,
    int image_width, std::uint64_t frame, std::uint64_t timestamp_ms);
const char* cross_reason_name(CrossReason reason);
const char* cross_phase_name(CrossPhase phase);

// 连续帧十字入口；先四角确认，再用本帧出口边线衔接，绝不缓存旧路线。
class CrossTracker
{
public:
    CrossStraightPath update(const cv::Mat& binary, const StartLine& start,
        const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
        const RoadTrace& observed,
        cv::Point2f lower_left, cv::Point2f lower_right, const DebugConfig& config,
        RingPhase phase, std::uint64_t frame, std::uint64_t timestamp_ms, int top_y = 60);
private:
    cv::Point2f upper_left_{-1, -1}, upper_right_{-1, -1};
    std::uint64_t frame_ = 0, timestamp_ = 0;
    CrossPhase phase_ = CrossPhase::Normal;
    unsigned exit_frames_ = 0;
};
}
#endif
