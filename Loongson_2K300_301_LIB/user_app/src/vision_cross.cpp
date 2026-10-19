#include "vision_cross.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <utility>

namespace vision
{
namespace
{
bool inside(cv::Point2f p, const cv::Mat& image)
{
    return std::isfinite(p.x) && std::isfinite(p.y) &&
        p.x > 0 && p.x < image.cols - 1 && p.y >= 0 && p.y < image.rows;
}
bool valid_input(const cv::Mat& image, const StartLine& start, const DebugConfig& config)
{
    return image.type() == CV_8UC1 && image.size() == cv::Size(320, 240) &&
        start.valid && start.y >= 0 && start.y < image.rows &&
        start.left_x >= 0 && start.left_x < start.right_x && start.right_x < image.cols &&
        valid_debug_config(config, image.rows);
}
float line_x(cv::Point2f lower, cv::Point2f upper, int y)
{
    return lower.x + (lower.y - y) / (lower.y - upper.y) * (upper.x - lower.x);
}
cv::Point2f far_corner(const BorderTrace& border, bool left_side)
{
    const auto points = process_border(border);
    // 远处弧形上角的局部转角较小；只作候选，随后必须通过四角几何和白色通道核验。
    // 不改原始D/U/?分类，也不把原始Unknown直接改成Upper。
    const auto corners = find_corner_candidates(calculate_border_turns(points), left_side, 45);
    if (corners.empty() || classify_corner(points, corners.front()) == CornerType::Invalid)
        return {-1, -1};
    const auto& corner = corners.front();
    const auto p = points[corner.point_index];
    const auto before = points[corner.point_index - 6];
    if (before.y - p.y < 3) return {-1, -1};
    return {319 - p.x, 239 - p.y};
}
}

cv::Point2f cross_entry_corner(const std::vector<cv::Point2f>& path,
    const std::vector<BorderTurn>& corners, const std::vector<CornerType>& types)
{
    if (corners.empty() || types.size() != corners.size() ||
        types.front() != CornerType::Lower || corners.front().point_index >= path.size())
        return {-1, -1};
    return path[corners.front().point_index];
}

const char* cross_reason_name(CrossReason reason)
{
    switch (reason)
    {
    case CrossReason::NoCorners: return "NO_PAIR";
    case CrossReason::BadInput: return "BAD_INPUT";
    case CrossReason::NoApproach: return "NO_APPROACH";
    case CrossReason::BadGeometry: return "GEOMETRY";
    case CrossReason::NoUpper: return "NO_UPPER";
    case CrossReason::Blocked: return "BLOCKED";
    case CrossReason::Ready: return "READY_4PT";
    case CrossReason::RingActive: return "RING_ACTIVE";
    case CrossReason::Ambiguous: return "AMBIGUOUS";
    }
    return "BAD_INPUT";
}

CrossStraightPath bridge_cross_corners(const cv::Mat& binary, const StartLine& start,
    const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
    const CrossCorners& c, const DebugConfig& config)
{
    CrossStraightPath result;
    result.corners = c;
    if (!valid_input(binary, start, config))
    {
        result.reason = CrossReason::BadInput;
        return result;
    }
    result.candidate = true;
    result.reason = CrossReason::BadGeometry;
    if (!inside(c.lower_left, binary) || !inside(c.lower_right, binary) ||
        !inside(c.upper_left, binary) || !inside(c.upper_right, binary) ||
        c.lower_left.y - c.upper_left.y < 8 || c.lower_right.y - c.upper_right.y < 8 ||
        c.lower_left.x >= c.lower_right.x || c.upper_left.x >= c.upper_right.x)
        return result;
    result.entry_y = static_cast<int>(std::ceil(std::max(c.lower_left.y, c.lower_right.y)));
    // 只覆盖两条有限补线共同可见的行，不越过上角继续外推。
    result.exit_y = static_cast<int>(std::ceil(std::max(c.upper_left.y, c.upper_right.y)));
    if (result.exit_y > start.y ||
        result.exit_y >= std::min(c.lower_left.y, c.lower_right.y)) return result;
    result.reason = CrossReason::NoApproach;
    if ((c.lower_left.y <= start.y &&
         (left.empty() || left.front() != cv::Point2f(start.left_x, start.y))) ||
        (c.lower_right.y <= start.y &&
         (right.empty() || right.front() != cv::Point2f(start.right_x, start.y)))) return result;
    std::size_t li = 0, ri = 0;
    RoadTrace bridge;
    for (int y = start.y; y >= result.exit_y; --y)
    {
        float lx, rx;
        if (y >= c.lower_left.y)
        {
            if (!sample_border_row(left, li, y, lx)) return result;
        }
        else lx = line_x(c.lower_left, c.upper_left, y);
        if (y >= c.lower_right.y)
        {
            if (!sample_border_row(right, ri, y, rx)) return result;
        }
        else rx = line_x(c.lower_right, c.upper_right, y);
        if (!std::isfinite(lx) || !std::isfinite(rx) || lx <= 0 || rx >= binary.cols - 1 ||
            rx - lx + 1 < config.min_width)
        {
            result.reason = CrossReason::BadGeometry;
            return result;
        }
        const int l = static_cast<int>(std::lround(lx)), r = static_cast<int>(std::lround(rx));
        const int center = (l + r) / 2;
        if (!bridge.center.empty() && std::abs(center - bridge.center.back().x) > config.max_shift)
        {
            result.reason = CrossReason::BadGeometry;
            return result;
        }
        for (int i = 1; i <= 5; ++i)
            if (binary.at<unsigned char>(y, l + (r - l) * i / 6) != kRoadWhite)
            {
                result.reason = CrossReason::Blocked;
                return result;
            }
        bridge.left.emplace_back(l, y); bridge.right.emplace_back(r, y);
        bridge.center.emplace_back(center, y);
    }
    result.reason = CrossReason::Ready;
    result.trace = std::move(bridge);
    return result;
}

CrossStraightPath recover_cross_straight(const cv::Mat& binary,
    const StartLine& start, const std::vector<cv::Point2f>& left,
    const std::vector<cv::Point2f>& right, cv::Point2f lc, cv::Point2f rc,
    const DebugConfig& config, RingPhase phase, int top_y)
{
    CrossStraightPath result;
    if (!valid_input(binary, start, config) || top_y < 0 || top_y >= start.y)
    {
        result.reason = CrossReason::BadInput;
        return result;
    }
    switch (phase)
    {
    case RingPhase::Entering: case RingPhase::Inside:
        result.reason = CrossReason::RingActive;
        return result;
    case RingPhase::Normal: case RingPhase::Approach:
    case RingPhase::EntryGap: case RingPhase::Fault:
    case RingPhase::Exiting: case RingPhase::Recovering:
        break;
    default:
        result.reason = CrossReason::BadInput;
        return result;
    }
    // 仅在入口碰边且缺下角时，从近处外侧白/黑边界补取本帧下角。
    // 中间车头可遮挡白路，不能用“最大连续白段”的内侧边缘当作路边。
    if ((!inside(lc, binary) || !inside(rc, binary)) &&
        (start.left_x == 0 || start.right_x == binary.cols - 1))
    {
        bool tried_left = inside(lc, binary), tried_right = inside(rc, binary);
        for (int y = binary.rows - 1; y > start.y && (!tried_left || !tried_right); y -= 4)
        {
            int l = 0, r = binary.cols - 1;
            while (l < binary.cols && binary.at<unsigned char>(y, l) != kRoadWhite) ++l;
            while (r >= 0 && binary.at<unsigned char>(y, r) != kRoadWhite) --r;
            if (r - l + 1 < config.min_width) continue;
            const bool take_left = !tried_left && l > 0 &&
                road_pixel_at(binary, l - 1, y) == kRoadBlack;
            const bool take_right = !tried_right && r < binary.cols - 1 &&
                road_pixel_at(binary, r + 1, y) == kRoadBlack;
            if (!take_left && !take_right) continue;
            BorderTrace near_left, near_right;
            trace_borders(binary, {true, y, l, r}, near_left, near_right, top_y);
            const auto entry = [](const BorderTrace& border, bool side)
            {
                const auto path = process_border(border);
                const auto corners = find_corner_candidates(calculate_border_turns(path), side);
                return cross_entry_corner(path, corners, classify_corners(path, corners));
            };
            // ponytail: 每侧仅尝试最近闭合种子一次；更多重试须先核验收益与耗时。
            if (take_left) { lc = entry(near_left, true); tried_left = true; }
            if (take_right) { rc = entry(near_right, false); tried_right = true; }
        }
    }
    if (!inside(lc, binary) || !inside(rc, binary) || lc.x >= rc.x) return result;
    result.candidate = true;
    result.corners.lower_left = lc; result.corners.lower_right = rc;
    result.entry_y = static_cast<int>(std::ceil(std::max(lc.y, rc.y)));
    result.reason = CrossReason::NoUpper;
    cv::Mat reversed;
    cv::flip(binary, reversed, -1);
    // 不限定画面中心或入口拟合线。逐条核验远端闭合白段；仅候选路口执行。
    for (int y = top_y; y < std::min(lc.y, rc.y) - 12; y += 4)
    {
        CrossStraightPath found;
        for (int x = 1; x < binary.cols - 1; )
        {
            if (binary.at<unsigned char>(y, x) != kRoadWhite) { ++x; continue; }
            const int l = x;
            while (x < binary.cols && binary.at<unsigned char>(y, x) == kRoadWhite) ++x;
            const int r = x - 1;
            if (l <= 1 || r >= binary.cols - 1 || r - l + 1 < config.min_width ||
                binary.at<unsigned char>(y, l - 1) != kRoadBlack ||
                binary.at<unsigned char>(y, r + 1) != kRoadBlack) continue;
            const StartLine seed{true, 239 - y, 319 - r, 319 - l};
            BorderTrace fl, fr;
            trace_borders(reversed, seed, fl, fr, 239 - start.y);
            // 旋转180度后左右交换；逆向的下角是原图出口上角候选。
            // 任一上角不合格都会拒绝该白段；左上角已失败时不再处理右上角。
            const auto upper_left = far_corner(fr, false);
            if (!inside(upper_left, binary) || upper_left.y < y + 8) continue;
            const auto upper_right = far_corner(fl, true);
            if (!inside(upper_right, binary) || upper_right.y < y + 8) continue;
            const CrossCorners corners{lc, rc, upper_left, upper_right};
            const auto candidate = bridge_cross_corners(binary, start, left, right, corners, config);
            if (candidate.reason != CrossReason::Ready)
            {
                if (candidate.reason == CrossReason::Blocked || candidate.reason == CrossReason::NoApproach)
                {
                    result.reason = candidate.reason;
                    result.corners = corners;
                }
                continue;
            }
            if (found.reason == CrossReason::Ready &&
                (cv::norm(found.corners.upper_left - corners.upper_left) > 12 ||
                 cv::norm(found.corners.upper_right - corners.upper_right) > 12))
            {
                result.reason = CrossReason::Ambiguous;
                return result;
            }
            found = candidate;
        }
        if (found.reason == CrossReason::Ready) return found;
    }
    return result;
}

VisionResult select_cross_result(const CrossStraightPath& cross, const RoadTrace& observed,
    const StartLine& start, const DebugConfig& config, int width,
    std::uint64_t frame, std::uint64_t timestamp_ms)
{
    VisionResult invalid;
    invalid.frame = frame;
    invalid.timestamp_ms = timestamp_ms;
    if (!start.valid || start.y < 0 || start.y >= 240 || width != 320 ||
        !valid_debug_config(config, 240) || cross.reason == CrossReason::BadInput ||
        cross.reason == CrossReason::BadGeometry)
        return invalid;
    if (!cross.candidate || start.y - config.lookahead > cross.entry_y)
        return make_vision_result(observed, start, config.lookahead, width, frame, timestamp_ms);
    const RoadTrace empty;
    auto result = make_vision_result(
        cross.reason == CrossReason::Ready ? cross.trace : empty,
        start, config.lookahead, width, frame, timestamp_ms);
    if (result.valid)
    {
        result.source = PathSource::CrossStraight;
        result.left_visible = result.right_visible = false;
    }
    return result;
}
}
