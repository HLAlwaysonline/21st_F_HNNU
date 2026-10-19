#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace vision
{
void draw_guidance_path(cv::Mat& image,
                        const std::vector<cv::Point2f>& left,
                        const std::vector<cv::Point2f>& right, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance)
{
    const int target_y = guidance.result.target_y;
    if (image.empty() || image.type() != CV_8UC3 || target_y < 0 || target_y >= image.rows) return;
    const auto draw = [&](const auto& points, const cv::Scalar& color)
    {
        std::vector<cv::Point> pixels;
        pixels.reserve(points.size());
        for (const auto& p : points)
        {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
                p.x < 0 || p.x >= image.cols || p.y < 0 || p.y >= image.rows) return;
            cv::Point pixel(static_cast<int>(std::lround(p.x)),
                            static_cast<int>(std::lround(p.y)));
            if (pixel.y < target_y)
            {
                if (!pixels.empty())
                {
                    auto previous = pixels.back();
                    if (cv::clipLine(cv::Rect(0, target_y, image.cols, image.rows - target_y),
                                     previous, pixel)) pixels.push_back(pixel);
                }
                break;
            }
            pixels.push_back(pixel);
            if (pixel.y == target_y) break;
        }
        if (pixels.size() > 1) cv::polylines(image, pixels, false, color, 1, cv::LINE_8);
    };
    if (guidance.result.valid && guidance.result.source == PathSource::CrossStraight)
    {
        draw(cross.trace.left, cv::Scalar(255, 0, 255));
        draw(cross.trace.right, cv::Scalar(255, 255, 0));
    }
    else
    {
        draw(left, cv::Scalar(255, 0, 255));
        draw(right, cv::Scalar(255, 255, 0));
    }
    if (!guidance.result.valid) return;
    const cv::Scalar green(0, 255, 0);
    switch (guidance.result.source)
    {
    case PathSource::ObservedPair: draw(observed.center, green); break;
    case PathSource::CrossStraight: draw(cross.trace.center, green); break;
    case PathSource::LeftNormal: case PathSource::RightNormal: draw(guidance.center, green); break;
    default: return;
    }
}

BorderTrace guidance_border_segment(const GuidanceBorder& border, bool follow_curve)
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
        if (follow_curve) continue;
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

namespace
{
GuidancePath normal_path(const cv::Mat& binary, const StartLine& start,
                         const GuidanceBorder& border, bool left_side, bool follow_curve,
                         const cv::Mat& H, const cv::Mat& inverse, float width,
                         const DebugConfig& config, std::uint64_t frame,
                         std::uint64_t timestamp, int top_y)
{
    GuidancePath output;
    const auto segment = guidance_border_segment(border, follow_curve);
    const auto ground = project_border_to_ground(segment, H,
        cv::Rect(0, top_y, binary.cols, start.y - top_y + 1), binary.size());
    const auto center = ground_path_to_image(make_ground_centerline(
        process_ground_border(ground), width, left_side), inverse, binary.size());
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
        if (!sample_border_row(center, index, y, x) || x < 1 || x > binary.cols - 2)
            return {};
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
    auto& result = output.result;
    result.frame = frame; result.timestamp_ms = timestamp;
    result.valid = result.target_found = true;
    result.target_y = target_y;
    result.center_x2 = static_cast<int>(std::lround(2 * target_x));
    result.deviation_x2 = result.center_x2 - binary.cols;
    result.valid_rows = static_cast<int>(output.center.size());
    // 只知道一侧及其法线中线，不伪造另一侧的实测可见性或实测像素路宽。
    result.source = left_side ? PathSource::LeftNormal : PathSource::RightNormal;
    output.reason = left_side ? "LEFT_NORMAL" : "RIGHT_NORMAL";
    return output;
}
}

GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const GuidanceBorder& left, const GuidanceBorder& right,
    const RingStatus& ring, const cv::Mat& H, float width, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp, int top_y)
{
    GuidancePath output;
    output.result.frame = frame; output.result.timestamp_ms = timestamp;
    if (binary.type() != CV_8UC1 || binary.size() != cv::Size(320, 240) ||
        !valid_debug_config(config, binary.rows) || !start.valid || top_y < 0 ||
        start.y < top_y || start.y >= binary.rows || start.y - config.lookahead < top_y)
    { output.reason = "BAD_INPUT"; return output; }
    output.result.target_y = start.y - config.lookahead;
    const VisionResult invalid = output.result;
    output.result = select_cross_result(cross, observed, start, config, binary.cols, frame, timestamp);
    if (output.result.source == PathSource::CrossStraight)
    { output.reason = cross.reason == CrossReason::UpperExtension ? "CROSS_EXIT" : "CROSS_4PT";
      return output; }
    if (cross.reason == CrossReason::BadInput || cross.reason == CrossReason::BadGeometry ||
        (cross.candidate && output.result.target_y <= cross.entry_y))
    { output.reason = "CROSS_WAIT"; return output; }

    int side = -1; // -1普通配对优先；0左；1右。左右阶段关系来自chose_line。
    bool follow_curve = false;
    switch (ring.phase)
    {
    case RingPhase::Entering: case RingPhase::Inside:
    case RingPhase::Exiting: case RingPhase::Recovering:
        if (!ring.observation_valid || ring.side == RingSide::None ||
            (ring.side != RingSide::Left && ring.side != RingSide::Right))
        { output.result = invalid;
          output.reason = "RING_WAIT"; return output; }
        side = ring.side == RingSide::Left ? 0 : 1;
        if (ring.phase == RingPhase::Inside || ring.phase == RingPhase::Recovering) side = 1 - side;
        follow_curve = ring.phase == RingPhase::Entering || ring.phase == RingPhase::Inside;
        break;
    case RingPhase::Normal: case RingPhase::Approach: case RingPhase::EntryGap: case RingPhase::Fault:
        break;
    default:
        output.result = invalid;
        output.reason = "BAD_INPUT"; return output;
    }
    if (side < 0 && output.result.valid)
    { output.reason = "OBSERVED_PAIR"; return output; }
    if (ring.phase == RingPhase::Fault)
    { output.reason = "RING_FAULT"; return output; }
    // H无效时只能保留原有输出，不凭未经标定的半宽产生新路径。
    if (H.type() != CV_64FC1 || H.rows != 3 || H.cols != 3 || !cv::checkRange(H) ||
        !std::isfinite(width) || width <= 0)
    { output.result = invalid;
      output.reason = "BAD_GEOMETRY"; return output; }
    cv::Mat inverse;
    if (cv::invert(H, inverse, cv::DECOMP_LU) == 0)
    { output.result = invalid;
      output.reason = "BAD_GEOMETRY"; return output; }
    const auto l = side == 1 ? GuidancePath{} : normal_path(binary, start, left, true,
        follow_curve, H, inverse, width, config, frame, timestamp, top_y);
    const auto r = side == 0 ? GuidancePath{} : normal_path(binary, start, right, false,
        follow_curve, H, inverse, width, config, frame, timestamp, top_y);
    if (l.result.valid && r.result.valid &&
        std::abs(l.result.center_x2 - r.result.center_x2) > 24) // 初始容差12px，不由最小白段宽度放大
    { output.reason = "NORMAL_DISAGREE"; return output; }
    // 两侧都通过且相近时固定优先左侧，不因覆盖点数差一两个而来回换侧。
    if (l.result.valid) return l;
    if (r.result.valid) return r;
    output.result = invalid;
    output.reason = side < 0 ? "NO_NORMAL" : "RING_WAIT";
    return output;
}
}
