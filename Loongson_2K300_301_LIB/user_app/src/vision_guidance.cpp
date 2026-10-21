#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <string>
#include <cstring>
#include <limits>

namespace vision
{
void draw_detected_corners(cv::Mat& image, const std::vector<cv::Point2f>& points,
    const std::vector<BorderTurn>& corners, const std::vector<CornerType>& types,
    bool left_side)
{
    if (image.empty() || image.type() != CV_8UC3 || types.size() != corners.size()) return;
    const cv::Scalar color = left_side ? cv::Scalar(255, 0, 255) : cv::Scalar(255, 255, 0);
    for (std::size_t i = 0; i < corners.size(); ++i)
    {
        if (types[i] == CornerType::Invalid || corners[i].point_index >= points.size()) continue;
        const auto& p = points[corners[i].point_index];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 ||
            p.x > image.cols - 1 || p.y > image.rows - 1) continue;
        const cv::Point pixel(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
        const char type = types[i] == CornerType::Lower ? 'D' :
                          types[i] == CornerType::Upper ? 'U' : '?';
        const std::string label = std::string(left_side ? "L" : "R") + type + std::to_string(i + 1);
        cv::circle(image, pixel, 4, color, 2, cv::LINE_8);
        int baseline = 0;
        const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.35, 1, &baseline);
        const cv::Point text(std::max(0, std::min(pixel.x + 6, image.cols - size.width - 1)),
            std::max(size.height + 1, std::min(pixel.y - 6, image.rows - baseline - 1)));
        cv::putText(image, label, text, cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0), 3);
        cv::putText(image, label, text, cv::FONT_HERSHEY_SIMPLEX, 0.35, color, 1);
    }
}

void draw_guidance_path(cv::Mat& image,
                        const BorderTrace& left, const BorderTrace& right, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance)
{
    const int target_y = guidance.result.target_y;
    if (image.empty() || image.type() != CV_8UC3) return;
    const auto draw = [&](const auto& points, const cv::Scalar& color, std::size_t count)
    {
        std::vector<cv::Point> pixels;
        pixels.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto& p = points[i];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
                p.x < 0 || p.x > image.cols - 1 || p.y < 0 || p.y > image.rows - 1) return;
            cv::Point pixel(static_cast<int>(std::lround(p.x)),
                            static_cast<int>(std::lround(p.y)));
            pixels.push_back(pixel);
        }
        if (pixels.size() > 1) cv::polylines(image, pixels, false, color, 1, cv::LINE_8);
        else if (pixels.size() == 1) image.at<cv::Vec3b>(pixels.front()) = cv::Vec3b(color[0], color[1], color[2]);
    };
    if (guidance.result.valid && guidance.result.source == PathSource::CrossStraight)
    {
        draw(cross.trace.left, cv::Scalar(255, 0, 255), cross.trace.left.size());
        draw(cross.trace.right, cv::Scalar(255, 255, 0), cross.trace.right.size());
    }
    else
    {
        if (left.stop_reason != BorderStopReason::InvalidSeed)
            draw(left.points, cv::Scalar(255, 0, 255), observed_border_size(left));
        if (right.stop_reason != BorderStopReason::InvalidSeed)
            draw(right.points, cv::Scalar(255, 255, 0), observed_border_size(right));
    }
    const cv::Scalar green(0, 255, 0);
    if (guidance.result.valid) switch (guidance.result.source)
    {
    case PathSource::ObservedPair: draw(observed.center, green, observed.center.size()); break;
    case PathSource::CrossStraight: draw(cross.trace.center, green, cross.trace.center.size()); break;
    case PathSource::LeftNormal: case PathSource::RightNormal: draw(guidance.center, green, guidance.center.size()); break;
    default: break;
    }
    if (target_y < 0 || target_y >= image.rows) return;
    cv::line(image, {0, target_y}, {image.cols - 1, target_y}, cv::Scalar(0, 0, 255), 1);
    if (guidance.result.valid && guidance.result.target_found &&
        guidance.result.source != PathSource::None && guidance.result.center_x2 >= 0 &&
        guidance.result.center_x2 <= 2 * (image.cols - 1))
        cv::circle(image, {guidance.result.center_x2, 2 * target_y}, 4,
                   cv::Scalar(255, 0, 255), cv::FILLED, cv::LINE_8, 1);
}

namespace
{
constexpr int kMinimumLookahead = 40; // 本帧至少有40行前瞻；用户指定更短值时不反向加长。

GuidancePath nearer_pair(const cv::Mat& binary, const StartLine& start, const RoadTrace& trace,
                        const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp)
{
    GuidancePath output;
    const auto count = std::min({trace.left.size(), trace.right.size(), trace.center.size()});
    if (!count) return output;
    if (trace.left.front() != cv::Point(start.left_x, start.y) ||
        trace.right.front() != cv::Point(start.right_x, start.y)) return output;
    const int distance = static_cast<int>(std::min<std::size_t>(config.lookahead, count - 1));
    if (distance < std::min(config.lookahead, kMinimumLookahead)) return output;
    for (int i = 0; i <= distance; ++i)
    {
        const auto l = trace.left[i], r = trace.right[i], c = trace.center[i];
        const int y = start.y - i;
        if (l.y != y || r.y != y || c.y != y || l.x <= 0 || l.x >= binary.cols - 1 ||
            r.x <= 0 || r.x >= binary.cols - 1 || l.x > r.x ||
            r.x - l.x + 1 < config.min_width || c.x != (l.x + r.x) / 2) return {};
        const cv::Point pixel((l.x + r.x + 1) / 2, y);
        for (int dx = -1; dx <= 1; ++dx)
            if (road_pixel_at(binary, pixel.x + dx, y) != kRoadWhite) return {};
        if (i)
        {
            const cv::Point previous((trace.left[i - 1].x + trace.right[i - 1].x + 1) / 2, y + 1);
            if (std::abs(pixel.x - previous.x) > config.max_shift) return {};
            cv::LineIterator pixels(binary, previous, pixel, 8);
            for (int j = 0; j < pixels.count; ++j, ++pixels)
                if (**pixels != kRoadWhite) return {};
        }
    }
    output.result = make_vision_result(trace, start, distance, binary.cols, frame, timestamp);
    output.reason = "PAIR_NEAR";
    return output;
}

BorderTrace trusted_segment(const GuidanceBorder& border)
{
    BorderTrace segment;
    const auto count = observed_border_size(border.raw);
    if (count < 3 || border.path.empty() || border.corners.size() != border.types.size())
        return segment;
    std::size_t begin = 0, end = count;
    std::size_t previous = 0;
    for (std::size_t i = 0; i < border.corners.size(); ++i)
    {
        const auto index = border.corners[i].point_index;
        if (index >= border.path.size() || (i && index <= previous) ||
            border.types[i] == CornerType::Invalid ||
            static_cast<unsigned>(border.types[i]) > static_cast<unsigned>(CornerType::Upper))
            return {};
        previous = index;
        const auto& corner = border.path[index];
        if (!std::isfinite(corner.x) || !std::isfinite(corner.y)) return {};
        // 滤波点下标不等于原始点下标；在可靠前缀内就近对应，不能直接混用。
        std::size_t nearest = begin;
        double distance = std::numeric_limits<double>::infinity();
        for (std::size_t j = begin; j < count; ++j)
        {
            const auto delta = cv::Point2f(border.raw.points[j]) - corner;
            const double d = delta.dot(delta);
            if (d < distance) { distance = d; nearest = j; }
        }
        if (distance > 25) return {}; // 滤波角应在原轮廓5像素以内，否则不推断
        if (i == 0 && border.types[i] == CornerType::Upper)
            begin = nearest;
        else
        {
            end = nearest + 1; // 下角/未知角之后可能是横向支路，不能继续偏移
            break;
        }
    }
    if (end <= begin + 2) return segment;
    segment.points.assign(border.raw.points.begin() + begin, border.raw.points.begin() + end);
    // 新点列已截在首次I之前；不把原尾段的I计数/下标伪装成新点列下标。
    segment.stop_reason = border.raw.stop_reason;
    return segment;
}

GuidancePath normal_path(const cv::Mat& binary, const StartLine& start,
                         const BorderTrace& segment, bool left_side,
                         const cv::Mat& H, const cv::Mat& inverse,
                         const DebugConfig& config, std::uint64_t frame,
                         std::uint64_t timestamp, int top_y)
{
    GuidancePath output;
    const auto ground = project_border_to_ground(segment, H,
        cv::Rect(0, top_y, binary.cols, start.y - top_y + 1), binary.size());
    const auto center = ground_path_to_image(make_ground_centerline(
        process_ground_border(ground), 445.0f, left_side), inverse, binary.size());
    if (center.size() < 3) return output;
    const int target_y = start.y - config.lookahead;
    // 允许法线近端落在起始行下方；只使用它与有效ROI相交的连续部分。
    const int near_y = std::min(start.y, static_cast<int>(std::floor(center.front().y)));
    // 不能只靠前瞻附近的一小截白线恢复路径：至少覆盖近端至前瞻跨度的3/4。
    // 允许法线偏移造成少量近端缩短，不外推补齐；保守拒绝远处上角孤段。
    if (near_y < start.y - config.lookahead / 4) return output;
    std::size_t index = 0;
    float target_x = -1;
    for (int y = near_y; y >= target_y; --y)
    {
        float x = -1;
        if (!sample_border_row(center, index, y, x)) break;
        if (x < 1 || x > binary.cols - 2) return {};
        const cv::Point pixel(static_cast<int>(std::lround(x)), y);
        if (road_pixel_at(binary, pixel.x - 1, y) != kRoadWhite ||
            road_pixel_at(binary, pixel.x, y) != kRoadWhite ||
            road_pixel_at(binary, pixel.x + 1, y) != kRoadWhite) return {};
        if (!output.center.empty())
        {
            const cv::Point previous(static_cast<int>(std::lround(output.center.back().x)), y + 1);
            if (std::abs(x - output.center.back().x) > config.max_shift) return {};
            // 连线穿过黑块/无效区也拒绝，不跳过坏行再接后面的白段。
            cv::LineIterator pixels(binary, previous, pixel, 8);
            for (int j = 0; j < pixels.count; ++j, ++pixels)
                if (**pixels != kRoadWhite) return {};
        }
        output.center.emplace_back(x, static_cast<float>(y));
        target_x = x;
    }
    if (output.center.empty()) return {};
    const int actual_y = static_cast<int>(output.center.back().y);
    const int actual_lookahead = start.y - actual_y;
    if (actual_lookahead < std::min(config.lookahead, kMinimumLookahead) ||
        near_y < start.y - actual_lookahead / 4) return {};
    auto& result = output.result;
    result.frame = frame; result.timestamp_ms = timestamp;
    result.valid = result.target_found = true;
    result.target_y = actual_y;
    result.center_x2 = static_cast<int>(std::lround(2 * target_x));
    result.deviation_x2 = result.center_x2 - binary.cols;
    result.valid_rows = static_cast<int>(output.center.size());
    // 只知道一侧及其法线中线，不伪造另一侧的实测可见性或实测像素路宽。
    result.source = left_side ? PathSource::LeftNormal : PathSource::RightNormal;
    output.reason = actual_y == target_y ? (left_side ? "LEFT_NORMAL" : "RIGHT_NORMAL") :
                                         (left_side ? "LEFT_NEAR" : "RIGHT_NEAR");
    return output;
}
}

GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp, int top_y)
{
    GuidancePath output;
    output.result.frame = frame; output.result.timestamp_ms = timestamp;
    if (binary.type() != CV_8UC1 || binary.size() != cv::Size(320, 240) ||
        !valid_debug_config(config, binary.rows) || !start.valid || top_y < 0 ||
        start.y < top_y || start.y >= binary.rows || start.y - config.lookahead < top_y)
    { output.reason = "BAD_INPUT"; return output; }
    output.result = select_cross_result(cross, observed, start, config, binary.cols, frame, timestamp);
    if (output.result.valid)
    {
        const int x = (output.result.center_x2 + 1) / 2;
        if (road_pixel_at(binary, x, output.result.target_y) != kRoadWhite)
        {
            output.result.valid = false;
            output.result.source = PathSource::None;
            output.reason = "CENTER_BLOCKED";
            return output;
        }
    }
    if (output.result.source == PathSource::CrossStraight)
        output.reason = cross.reason == CrossReason::UpperExtension ? "CROSS_EXIT" : "CROSS_4PT";
    else if (cross.reason == CrossReason::BadInput || cross.reason == CrossReason::BadGeometry ||
             (cross.candidate && output.result.target_y <= cross.entry_y))
        output.reason = "CROSS_WAIT";
    else
        output.reason = output.result.valid ? "OBSERVED_PAIR" : "NO_PAIR";
    return output;
}

GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const GuidanceBorder& left, const GuidanceBorder& right,
    const cv::Mat& H, const cv::Mat& inverse, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp, int top_y)
{
    auto output = select_guidance_path(binary, start, observed, cross, config, frame, timestamp, top_y);
    if (output.result.valid || std::strcmp(output.reason, "NO_PAIR") != 0) return output;
    auto pair = nearer_pair(binary, start, observed, config, frame, timestamp);
    const auto fallback = [&]() { return pair.result.valid ? pair : output; };
    if (H.type() != CV_64FC1 || H.size() != cv::Size(3, 3) || !cv::checkRange(H) ||
        inverse.type() != CV_64FC1 || inverse.size() != cv::Size(3, 3) || !cv::checkRange(inverse))
        return fallback();
    const auto l = trusted_segment(left), r = trusted_segment(right);
    const auto reaches_target = [&](const BorderTrace& segment, int distance) {
        if (segment.points.size() < 3 ||
            segment.points.front().y < start.y - distance / 4) return false;
        return std::any_of(segment.points.begin(), segment.points.end(),
            [&](cv::Point p) { return p.y <= start.y - distance; });
    };
    bool use_left = reaches_target(l, config.lookahead), use_right = reaches_target(r, config.lookahead);
    // 优先保留能覆盖原前瞻的唯一可信侧；双方都不够远时才检验近前瞻。
    if (!use_left && !use_right)
    {
        const int minimum = std::min(config.lookahead, kMinimumLookahead);
        use_left = reaches_target(l, minimum); use_right = reaches_target(r, minimum);
    }
    // ponytail: 只处理唯一可信侧；两侧都能覆盖却配对失败时，不用单边绕过原保护。
    if (use_left == use_right) return fallback();
    auto single = normal_path(binary, start, use_left ? l : r, use_left,
        H, inverse, config, frame, timestamp, top_y);
    if (single.result.valid && (!pair.result.valid || single.result.target_y < pair.result.target_y))
        return single;
    return fallback();
}
}
