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
// x=a*y+b；只拟合入口前的小段直道，不把横向支路纳入拟合。
bool fit_edge(const std::vector<cv::Point>& points, int first, int last, cv::Vec2f& model)
{
    std::vector<cv::Point2f> sample;
    for (int i = first; i <= last; ++i) sample.emplace_back(points[i]);
    cv::Vec4f line;
    cv::fitLine(sample, line, cv::DIST_L2, 0, 0.01, 0.01);
    if (!std::isfinite(line[0]) || !std::isfinite(line[1]) || std::abs(line[1]) < 0.4f)
        return false;
    model = {line[0] / line[1], line[2] - line[0] / line[1] * line[3]};
    if (!std::isfinite(model[1]) || std::abs(model[0]) > 1.5f) return false;
    for (const auto& p : sample)
        if (std::abs(p.x - (model[0] * p.y + model[1])) > 2.0f) return false;
    return true;
}
bool white_run(const cv::Mat& image, int y, int center, int& l, int& r)
{
    const auto* row = image.ptr<unsigned char>(y);
    if (row[center] != kRoadWhite) return false;
    l = r = center;
    while (l > 0 && row[l - 1] == kRoadWhite) --l;
    while (r < image.cols - 1 && row[r + 1] == kRoadWhite) ++r;
    return true;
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
    case CrossReason::NoWidening: return "NO_WIDENING";
    case CrossReason::NoExit: return "NO_EXIT";
    case CrossReason::Blocked: return "BLOCKED";
    case CrossReason::Ready: return "READY";
    case CrossReason::RingActive: return "RING_ACTIVE";
    }
    return "BAD_INPUT";
}

CrossStraightPath recover_cross_straight(const cv::Mat& binary,
    const StartLine& start, const RoadTrace& observed,
    cv::Point2f lc, cv::Point2f rc, const DebugConfig& config, RingPhase ring_phase, int top_y)
{
    CrossStraightPath result;
    if (binary.type() != CV_8UC1 || binary.size() != cv::Size(320, 240) ||
        !start.valid || start.y < 0 || start.y >= binary.rows || top_y < 0 ||
        top_y >= start.y || !valid_debug_config(config, binary.rows))
    {
        result.reason = CrossReason::BadInput;
        return result;
    }
    switch (ring_phase)
    {
    case RingPhase::Entering:
    case RingPhase::Inside:
    case RingPhase::Exiting:
    case RingPhase::Recovering:
        result.reason = CrossReason::RingActive;
        return result;
    case RingPhase::Normal:
    case RingPhase::Approach:
    case RingPhase::EntryGap:
    case RingPhase::Fault:
        break; // FAULT保留告警，但不把“未知阶段”当作“正在绕环”。
    default:
        result.reason = CrossReason::BadInput;
        return result;
    }
    // 斜向或错位十字的两入口拐点可以不等高，后面核验共同展开与出口。
    if (!inside(lc, binary) || !inside(rc, binary) || lc.x >= rc.x ||
        std::min(lc.y, rc.y) < top_y + 12)
        return result;
    result.candidate = true;
    result.entry_y = static_cast<int>(std::ceil(std::max(lc.y, rc.y))) + 10;
    result.reason = CrossReason::NoApproach;
    const auto n = observed.center.size();
    if (result.entry_y > start.y - 11 || n > static_cast<std::size_t>(start.y + 1) ||
        observed.left.size() != n || observed.right.size() != n ||
        n <= static_cast<std::size_t>(start.y - result.entry_y)) return result;
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto& l = observed.left[i]; const auto& r = observed.right[i];
        if (l.y != start.y - static_cast<int>(i) || r.y != l.y ||
            observed.center[i].y != l.y || l.x <= 0 || r.x >= binary.cols - 1 ||
            r.x - l.x + 1 < config.min_width)
        {
            // 远处同行边界碰边不应抹掉入口前仍可靠的拟合段。
            if (i <= static_cast<std::size_t>(start.y - result.entry_y)) return result;
            break;
        }
    }
    const int last = start.y - result.entry_y;
    const int first = std::max(0, last - 29);
    if (last - first < 11 || observed.left.front() != cv::Point(start.left_x, start.y) ||
        observed.right.front() != cv::Point(start.right_x, start.y)) return result;
    cv::Vec2f lm, rm;
    if (!fit_edge(observed.left, first, last, lm) || !fit_edge(observed.right, first, last, rm))
        return result;

    // ponytail: 原图直线入口模型仅用于已确认出口的本帧桥接；弯曲入口/全盲区不外推。
    int widened_rows = 0;
    bool widened = false;
    RoadTrace outlet;
    for (int y = result.entry_y - 1; y >= top_y; --y)
    {
        const float pl = lm[0] * y + lm[1], pr = rm[0] * y + rm[1];
        const float width = pr - pl + 1;
        if (!std::isfinite(pl) || !std::isfinite(pr) || pl <= 0 || pr >= binary.cols - 1 ||
            width < config.min_width) break;
        int l, r;
        if (!white_run(binary, y, static_cast<int>(std::lround((pl + pr) / 2)), l, r))
        {
            widened_rows = 0;
            outlet = RoadTrace{};
            continue;
        }
        const bool wide = pl - l >= config.cross_expand && r - pr >= config.cross_expand;
        widened_rows = wide ? widened_rows + 1 : 0;
        if (widened_rows >= 3) widened = true;
        const float tolerance = 3 + 0.2f * width;
        const bool matches = widened && y <= std::min(lc.y, rc.y) - 6 &&
            l > 0 && r < binary.cols - 1 && binary.at<unsigned char>(y, l - 1) == kRoadBlack &&
            binary.at<unsigned char>(y, r + 1) == kRoadBlack &&
            std::abs(l - pl) <= tolerance && std::abs(r - pr) <= tolerance &&
            r - l + 1 >= 0.65f * width && r - l + 1 <= 1.35f * width;
        const bool continuous = outlet.left.empty() ||
            (std::abs(l - outlet.left.back().x) <= 3 && std::abs(r - outlet.right.back().x) <= 3);
        if (!matches || !continuous) outlet = RoadTrace{};
        if (matches)
        {
            outlet.left.emplace_back(l, y); outlet.right.emplace_back(r, y);
            outlet.center.emplace_back((l + r) / 2, y);
            if (outlet.left.size() >= 8) break;
        }
    }
    result.candidate = widened;
    result.reason = !widened ? CrossReason::NoWidening : CrossReason::NoExit;
    if (outlet.left.size() < 8) return result;
    result.exit_y = outlet.left.front().y;
    RoadTrace bridge;
    const auto entry_l = observed.left[last], entry_r = observed.right[last];
    for (int y = start.y; y >= outlet.left.back().y; --y)
    {
        int l, r;
        if (y >= result.entry_y)
        {
            l = observed.left[start.y - y].x; r = observed.right[start.y - y].x;
        }
        else if (y > result.exit_y)
        {
            const float t = float(result.entry_y - y) / (result.entry_y - result.exit_y);
            l = static_cast<int>(std::lround(entry_l.x + t * (outlet.left.front().x - entry_l.x)));
            r = static_cast<int>(std::lround(entry_r.x + t * (outlet.right.front().x - entry_r.x)));
        }
        else
        {
            l = outlet.left[result.exit_y - y].x; r = outlet.right[result.exit_y - y].x;
        }
        const int center = (l + r) / 2;
        bool clear = l > 0 && r < binary.cols - 1 && r - l + 1 >= config.min_width &&
            (bridge.center.empty() || std::abs(center - bridge.center.back().x) <= config.max_shift);
        for (int i = 1; clear && i <= 5; ++i)
            clear = binary.at<unsigned char>(y, l + (r - l) * i / 6) == kRoadWhite;
        if (!clear)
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

VisionResult select_cross_result(const CrossStraightPath& cross, const RoadTrace& observed,
    const StartLine& start, const DebugConfig& config, int width,
    std::uint64_t frame, std::uint64_t timestamp_ms)
{
    VisionResult invalid;
    invalid.frame = frame;
    invalid.timestamp_ms = timestamp_ms;
    if (!start.valid || start.y < 0 || start.y >= 240 || width != 320 ||
        !valid_debug_config(config, 240) || cross.reason == CrossReason::BadInput)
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
        // 虚拟边界不是可见的实测边界；画面另外标注来源，不显示BOTH VISIBLE。
        result.left_visible = result.right_visible = false;
    }
    return result;
}
}
