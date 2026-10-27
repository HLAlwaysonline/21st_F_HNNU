#include "vision_cross.hpp"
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
    return image.type() == CV_8UC1 && supported_image_size(image.size()) &&
        start.valid && start.y >= 0 && start.y < image.rows &&
        start.left_x >= 0 && start.left_x < start.right_x && start.right_x < image.cols &&
        valid_debug_config(config, image.rows);
}
float line_x(cv::Point2f lower, cv::Point2f upper, int y)
{
    return lower.x + (lower.y - y) / (lower.y - upper.y) * (upper.x - lower.x);
}
cv::Point2f far_corner(const BorderTrace& border, bool left_side, cv::Size size,
                       std::vector<cv::Point2f>* ahead = nullptr)
{
    const auto points = process_border(border, size);
    // 远处弧形上角的局部转角较小；只作候选，随后必须通过四角几何和白色通道核验。
    // 不改原始D/U/?分类，也不把原始Unknown直接改成Upper。
    const auto corners = find_corner_candidates(calculate_border_turns(points), left_side, 45);
    if (corners.empty() || classify_corner(points, corners.front()) == CornerType::Invalid)
        return {-1, -1};
    const auto& corner = corners.front();
    const auto p = points[corner.point_index];
    const auto before = points[corner.point_index - 6];
    if (before.y - p.y < 3 * image_scale(size.width)) return {-1, -1};
    if (ahead)
        for (std::size_t i = corner.point_index + 1; i > 0; --i)
            ahead->emplace_back(size.width - 1 - points[i - 1].x, size.height - 1 - points[i - 1].y);
    return {size.width - 1 - p.x, size.height - 1 - p.y};
}

CrossReason append_row(const cv::Mat& binary, RoadTrace& trace, int y,
                       float lx, float rx, const DebugConfig& config)
{
    if (!std::isfinite(lx) || !std::isfinite(rx) || lx <= 0 || rx >= binary.cols - 1 ||
        rx - lx + 1 < config.min_width) return CrossReason::BadGeometry;
    const int l = static_cast<int>(std::lround(lx)), r = static_cast<int>(std::lround(rx));
    const int center = (l + r) / 2;
    if (!trace.center.empty() && std::abs(center - trace.center.back().x) > config.max_shift)
        return CrossReason::BadGeometry;
    int visible = 0;
    for (int i = 1; i <= 5; ++i)
    {
        const int x = l + (r - l) * i / 6;
        if (vehicle_occluded(x, y, binary.size())) continue; // 不可观测，不计作白色；其余样本仍核验。
        if (binary.at<unsigned char>(y, x) != kRoadWhite)
            return CrossReason::Blocked;
        ++visible;
    }
    if (!visible) return CrossReason::Blocked;
    trace.left.emplace_back(l, y); trace.right.emplace_back(r, y);
    trace.center.emplace_back(center, y);
    return CrossReason::Ready;
}

bool exit_line(const std::vector<cv::Point2f>& path, cv::Point2f upper,
               double& slope, double& intercept, float scale)
{
    std::vector<cv::Point2f> support;
    // 资料的x(y)=a*y+b：上角前方5～15行取样，排除横向支路和拐角。
    std::size_t index = 0;
    for (int y = static_cast<int>(std::floor(upper.y)) - std::max(1, static_cast<int>(std::lround(5 * scale)));
         y >= 0 && y >= upper.y - 15 * scale; --y)
    {
        float x;
        if (sample_border_row(path, index, y, x)) support.emplace_back(x, y);
    }
    if (support.size() < static_cast<std::size_t>(std::max(3, static_cast<int>(std::lround(7 * scale)))) || support.front().y - support.back().y < 6 * scale) return false;
    double sx = 0, sy = 0;
    for (const auto p : support) { sx += p.x; sy += p.y; }
    const double mx = sx / support.size(), my = sy / support.size();
    double covariance = 0, variance = 0;
    for (const auto p : support)
    { covariance += (p.y - my) * (p.x - mx); variance += (p.y - my) * (p.y - my); }
    if (variance < 1e-6) return false;
    slope = covariance / variance;
    intercept = mx - slope * my;
    if (!std::isfinite(slope) || !std::isfinite(intercept) ||
        std::abs(intercept + slope * upper.y - upper.x) > 5 * scale) return false;
    for (const auto& p : support)
        if (std::abs(intercept + slope * p.y - p.x) > 2.5 * scale) return false;
    return true;
}

CrossStraightPath extend_exit(const cv::Mat& binary, const StartLine& start,
    const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
    cv::Point2f lc, cv::Point2f rc, cv::Point2f ul, cv::Point2f ur,
    const std::vector<cv::Point2f>& far_left, const std::vector<cv::Point2f>& far_right,
    const DebugConfig& config, int seed_y)
{
    CrossStraightPath output;
    output.reason = CrossReason::BadGeometry;
    output.corners = {lc, rc, ul, ur};
    output.entry_y = start.y; output.exit_y = seed_y;
    if (seed_y > start.y) return output;
    double slopes[2]{}, intercepts[2]{};
    if (ul.x >= ur.x || (!inside(lc, binary) && !exit_line(far_left, ul, slopes[0], intercepts[0], image_scale(binary.cols))) ||
        (!inside(rc, binary) && !exit_line(far_right, ur, slopes[1], intercepts[1], image_scale(binary.cols)))) return output;
    std::size_t near_indices[2]{}, far_indices[2]{};
    RoadTrace trace;
    for (int y = start.y; y >= seed_y; --y)
    {
        float x[2]{};
        for (int side = 0; side < 2; ++side)
        {
            const auto upper = side ? ur : ul, lower = side ? rc : lc;
            if (y < upper.y)
            {
                if (!sample_border_row(side ? far_right : far_left, far_indices[side], y, x[side]))
                    return output;
            }
            else if (!inside(lower, binary))
            {
                x[side] = intercepts[side] + slopes[side] * y;
                // 下角离场且该侧起点确实贴框：只裁近端推断线，不裁出口实测点。
                // 仍由append_row和最终中线逐行核验白区，不把画框当实测边界。
                if (std::isfinite(x[side]))
                {
                    if (side == 0 && start.left_x == 0) x[side] = std::max(1.0f, x[side]);
                    if (side == 1 && start.right_x == binary.cols - 1)
                        x[side] = std::min(float(binary.cols - 2), x[side]);
                }
            }
            else if (lower.y - upper.y < 8 * image_scale(binary.cols)) return output;
            else if (y < lower.y) x[side] = line_x(lower, upper, y);
            else if (!sample_border_row(side ? right : left, near_indices[side], y, x[side]))
                return output;
        }
        const auto row_reason = append_row(binary, trace, y, x[0], x[1], config);
        if (row_reason != CrossReason::Ready) { output.reason = row_reason; return output; }
    }
    output.reason = CrossReason::UpperExtension;
    output.candidate = true;
    output.trace = std::move(trace);
    return output;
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
    case CrossReason::UpperExtension: return "UPPER_EXTEND";
    case CrossReason::ExitRecovery: return "EXIT_PAIR";
    }
    return "BAD_INPUT";
}

const char* cross_phase_name(CrossPhase phase)
{
    switch (phase)
    {
    case CrossPhase::Normal: return "NORMAL";
    case CrossPhase::FourCorners: return "4PT";
    case CrossPhase::UpperContinuation: return "UPPER";
    case CrossPhase::ExitRecovery: return "RECOVER";
    }
    return "NORMAL";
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
        c.lower_left.y - c.upper_left.y < 8 * image_scale(binary.cols) || c.lower_right.y - c.upper_right.y < 8 * image_scale(binary.cols) ||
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
        const auto row_reason = append_row(binary, bridge, y, lx, rx, config);
        if (row_reason != CrossReason::Ready) { result.reason = row_reason; return result; }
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
    // 下角只取本帧ROI内的观测；不再到被跳过的底部区域补取角点。
    result.corners.lower_left = lc; result.corners.lower_right = rc;
    if (!inside(lc, binary) || !inside(rc, binary) || lc.x >= rc.x) return result;
    result.candidate = true;
    result.entry_y = static_cast<int>(std::ceil(std::max(lc.y, rc.y)));
    result.reason = CrossReason::NoUpper;
    cv::Mat reversed;
    cv::flip(binary, reversed, -1);
    // 不限定画面中心或入口拟合线。逐条核验远端闭合白段；仅候选路口执行。
    for (int y = top_y; y < std::min(lc.y, rc.y) - 12 * image_scale(binary.cols); y += std::max(1, binary.cols / 80))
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
            const StartLine seed{true, binary.rows - 1 - y, binary.cols - 1 - r, binary.cols - 1 - l};
            BorderTrace fl, fr;
            trace_borders(reversed, seed, fl, fr, binary.rows - 1 - start.y);
            // 旋转180度后左右交换；逆向的下角是原图出口上角候选。
            // 任一上角不合格都会拒绝该白段；左上角已失败时不再处理右上角。
            std::vector<cv::Point2f> far_left, far_right;
            const auto upper_left = far_corner(fr, false, binary.size(), &far_left);
            if (!inside(upper_left, binary) || upper_left.y < y + 8 * image_scale(binary.cols)) continue;
            const auto upper_right = far_corner(fl, true, binary.size(), &far_right);
            if (!inside(upper_right, binary) || upper_right.y < y + 8 * image_scale(binary.cols)) continue;
            const CrossCorners corners{lc, rc, upper_left, upper_right};
            auto candidate = extend_exit(binary, start, left, right, lc, rc,
                upper_left, upper_right, far_left, far_right, config, y);
            if (candidate.reason == CrossReason::UpperExtension)
            {
                candidate.reason = CrossReason::Ready;
                candidate.entry_y = result.entry_y;
            }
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
                (cv::norm(found.corners.upper_left - corners.upper_left) > 12 * image_scale(binary.cols) ||
                 cv::norm(found.corners.upper_right - corners.upper_right) > 12 * image_scale(binary.cols)))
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

CrossStraightPath CrossTracker::update(const cv::Mat& binary, const StartLine& start,
    const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
    const RoadTrace& observed,
    cv::Point2f lc, cv::Point2f rc, const DebugConfig& config, RingPhase phase,
    std::uint64_t frame, std::uint64_t timestamp, int top_y)
{
    auto result = recover_cross_straight(binary, start, left, right, lc, rc, config, phase, top_y);
    const bool discontinuity = frame_ &&
        (frame <= frame_ || timestamp <= timestamp_ || timestamp - timestamp_ > 500);
    if (frame != frame_ + 1) exit_frames_ = 0;
    if (discontinuity || !frame || !timestamp || binary.type() != CV_8UC1 ||
        !supported_image_size(binary.size()) || !valid_debug_config(config, binary.rows) ||
        result.reason == CrossReason::RingActive)
    {
        phase_ = CrossPhase::Normal; exit_frames_ = 0;
        frame_ = frame; timestamp_ = timestamp;
        return result;
    }
    frame_ = frame; timestamp_ = timestamp;
    if (result.reason == CrossReason::Ready)
    {
        upper_left_ = result.corners.upper_left; upper_right_ = result.corners.upper_right;
        if (phase_ == CrossPhase::Normal) phase_ = CrossPhase::FourCorners;
        else if (phase_ == CrossPhase::ExitRecovery) phase_ = CrossPhase::UpperContinuation;
        exit_frames_ = 0;
        result.phase = phase_;
        if (phase_ == CrossPhase::UpperContinuation) result.entry_y = start.y;
        return result;
    }
    if (phase_ == CrossPhase::Normal) return result;
    // 连续帧只保留阶段和上角位置，不保留旧补线；识别失败不能被当作通过十字。
    const bool recovering = phase_ == CrossPhase::ExitRecovery;
    if (recovering || !inside(lc, binary) || !inside(rc, binary)) phase_ = CrossPhase::UpperContinuation;
    result.phase = phase_;
    result.candidate = true;
    // 双下角仍在本帧中时沿用实测入口，缺上角不等于近端道路也进入了十字。
    if (result.reason != CrossReason::NoUpper) result.entry_y = start.y;
    if (result.reason != CrossReason::NoCorners)
    { exit_frames_ = 0; return result; }
    result.reason = CrossReason::NoUpper;
    lc = result.corners.lower_left; rc = result.corners.lower_right;
    const int exit_y = std::min(start.y - config.lookahead,
        std::max(top_y, static_cast<int>(std::floor(std::min(upper_left_.y, upper_right_.y) -
                                                   8 * image_scale(binary.cols)))));
    bool pair_ready = !inside(lc, binary) && !inside(rc, binary) &&
        observed.left.size() == observed.right.size() &&
        observed.left.size() == observed.center.size() &&
        !observed.center.empty() && observed.left.front() == cv::Point(start.left_x, start.y) &&
        observed.right.front() == cv::Point(start.right_x, start.y) &&
        observed.center.back().y <= exit_y;
    cv::Mat reversed;
    cv::flip(binary, reversed, -1);
    unsigned attempts = 0;
    bool upper_seen = false;
    // 双边已恢复时均匀覆盖其实测段，避免24次预算耗尽而永远无法确认退出。
    const int seed_top = pair_ready ? std::max(top_y, observed.center.back().y) : top_y;
    const int row_step = std::max(std::max(1, binary.cols / 80),
        pair_ready ? (start.y - seed_top + 24) / 24 : 1);
    for (int y = seed_top; y <= start.y && y < binary.rows - 16 * image_scale(binary.cols); y += row_step)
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
            // 已有双边时只核验其当前白段，远处桌椅/相邻赛道不占用24次预算。
            if (pair_ready && (start.y - y >= static_cast<int>(observed.center.size()) ||
                observed.center[start.y - y].x < l || observed.center[start.y - y].x > r)) continue;
            // 只重捕获已确认出口附近的白段；不为两旁杂白消耗轮廓跟踪预算。
            if (r < upper_left_.x - 64 * image_scale(binary.cols) || l > upper_right_.x + 64 * image_scale(binary.cols)) continue;
            // ponytail: 续行最多24个闭合出口种子；12个会截断实拍F219的合法出口。
            if (++attempts > 24) { exit_frames_ = 0; return result; }
            BorderTrace fl, fr;
            trace_borders(reversed, {true, binary.rows - 1 - y, binary.cols - 1 - r, binary.cols - 1 - l}, fl, fr, binary.rows - 1 - start.y);
            std::vector<cv::Point2f> far_left, far_right;
            const auto ul = far_corner(fr, false, binary.size(), &far_left);
            const auto ur = far_corner(fl, true, binary.size(), &far_right);
            // 上角应逐渐接近起扫行；避免把远处新弯道的角点续认成旧上角。
            const bool have_left = inside(ul, binary) && ul.y >= y + 8 * image_scale(binary.cols) &&
                ul.y >= upper_left_.y - 8 * image_scale(binary.cols) &&
                cv::norm(ul - upper_left_) <= 64 * image_scale(binary.cols);
            const bool have_right = inside(ur, binary) && ur.y >= y + 8 * image_scale(binary.cols) &&
                ur.y >= upper_right_.y - 8 * image_scale(binary.cols) &&
                cv::norm(ur - upper_right_) <= 64 * image_scale(binary.cols);
            upper_seen = upper_seen || have_left || have_right;
            if (!have_left || !have_right) continue;
            const auto candidate = extend_exit(binary, start, left, right, lc, rc,
                ul, ur, far_left, far_right, config, y);
            if (candidate.reason != CrossReason::UpperExtension)
            { result.reason = candidate.reason; continue; }
            if (found.reason == CrossReason::UpperExtension &&
                (cv::norm(found.corners.upper_left - ul) > 12 * image_scale(binary.cols) ||
                 cv::norm(found.corners.upper_right - ur) > 12 * image_scale(binary.cols)))
            {
                result.reason = CrossReason::Ambiguous;
                result.candidate = true; result.entry_y = start.y;
                exit_frames_ = 0;
                return result;
            }
            found = candidate;
        }
        if (found.reason == CrossReason::UpperExtension)
        {
            upper_left_ = found.corners.upper_left; upper_right_ = found.corners.upper_right;
            exit_frames_ = 0;
            found.phase = phase_;
            return found;
        }
    }
    // 上角不再可见后，只用本帧实测双边确认出口；不能用贴框、单边或推断线计数。
    // 核验到目标行及上次两上角前方，避免仅近端一小段恢复便退出。
    pair_ready = pair_ready && !upper_seen;
    RoadTrace checked;
    for (std::size_t i = 0; pair_ready && i < observed.center.size(); ++i)
    {
        const auto l = observed.left[i], r = observed.right[i];
        if (l.y < exit_y) break;
        pair_ready = l.y == start.y - static_cast<int>(i) && r.y == l.y &&
            append_row(binary, checked, l.y, l.x, r.x, config) == CrossReason::Ready;
    }
    if (!pair_ready) { exit_frames_ = 0; return result; }
    exit_frames_ = recovering ? exit_frames_ + 1 : 1;
    phase_ = exit_frames_ >= 3 ? CrossPhase::Normal : CrossPhase::ExitRecovery;
    result.phase = phase_;
    result.reason = phase_ == CrossPhase::Normal ? CrossReason::NoCorners : CrossReason::ExitRecovery;
    result.candidate = false;
    return result;
}

VisionResult select_cross_result(const CrossStraightPath& cross, const RoadTrace& observed,
    const StartLine& start, const DebugConfig& config, int width,
    std::uint64_t frame, std::uint64_t timestamp_ms)
{
    VisionResult invalid;
    invalid.frame = frame;
    invalid.timestamp_ms = timestamp_ms;
    if (!start.valid || start.y < 0 || start.y >= width * 3 / 4 || (width != 320 && width != 160) ||
        !valid_debug_config(config, width * 3 / 4) || cross.reason == CrossReason::BadInput ||
        cross.reason == CrossReason::BadGeometry)
        return invalid;
    if (!cross.candidate || start.y - config.lookahead > cross.entry_y)
        return make_vision_result(observed, start, config.lookahead, width, frame, timestamp_ms);
    const RoadTrace empty;
    auto result = make_vision_result(
        cross.reason == CrossReason::Ready || cross.reason == CrossReason::UpperExtension ? cross.trace : empty,
        start, config.lookahead, width, frame, timestamp_ms);
    if (result.valid)
    {
        result.source = PathSource::CrossStraight;
        result.left_visible = result.right_visible = false;
    }
    return result;
}
}
