#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <string>
#include <cstring>
#include <limits>

namespace vision
{
RingArcTarget sample_ring_arc_target(const cv::Mat& binary,
    const std::vector<cv::Point2f>& center,const cv::Mat& H,float distance_mm)
{
    RingArcTarget target;
    if(binary.type()!=CV_8UC1 || !supported_image_size(binary.size()) ||
        center.size()<2 || center.size()>512 || !std::isfinite(distance_mm) || distance_mm<=0 ||
        H.type()!=CV_64FC1 || H.size()!=cv::Size(3,3) || !cv::checkRange(H)) return target;
    const auto& first=center.front();
    const double reference=H.at<double>(2,0)*first.x+H.at<double>(2,1)*first.y+H.at<double>(2,2);
    const double scale=std::abs(H.at<double>(2,0)*first.x)+
        std::abs(H.at<double>(2,1)*first.y)+std::abs(H.at<double>(2,2));
    if(!std::isfinite(reference) || scale==0 || std::abs(reference)<=1e-9*scale) return target;
    const cv::Mat normalized=H/reference;
    cv::Mat inverse;
    if(!cv::checkRange(normalized) || !cv::invert(normalized,inverse) || !cv::checkRange(inverse)) return target;
    for(auto p:center)
    {
        const double w=normalized.at<double>(2,0)*p.x+normalized.at<double>(2,1)*p.y+normalized.at<double>(2,2);
        if(!std::isfinite(p.x) || !std::isfinite(p.y) || p.x<1 || p.x>binary.cols-2 ||
            p.y<0 || p.y>binary.rows-1 || !std::isfinite(w) || w<=1e-9)
            return target;
    }
    std::vector<cv::Point2f> ground;
    cv::perspectiveTransform(center,ground,normalized);
    for(auto p:ground) if(!std::isfinite(p.x) || !std::isfinite(p.y)) return target;
    const auto white=[&](cv::Point from,cv::Point to) {
        cv::LineIterator pixels(binary,from,to,8);
        for(int i=0;i<pixels.count;++i,++pixels)
            for(int dx=-1;dx<=1;++dx)
                if(road_pixel_at(binary,pixels.pos().x+dx,pixels.pos().y)!=kRoadWhite ||
                    vehicle_occluded(pixels.pos().x+dx,pixels.pos().y,binary.size())) return false;
        return true;
    };
    cv::Point previous(cvRound(first.x),cvRound(first.y));
    if(!white(previous,previous)) {target.reason=RingArcReason::Blocked;return target;}
    double remaining=distance_mm;
    for(std::size_t i=1;i<ground.size();++i)
    {
        const double length=cv::norm(ground[i]-ground[i-1]);
        if(length<=1e-6) continue;
        cv::Point2f end=center[i];
        const bool reached=length>=remaining;
        if(reached)
        {
            std::vector<cv::Point2f> point{ground[i-1]+(ground[i]-ground[i-1])*float(remaining/length)};
            cv::perspectiveTransform(point,point,inverse);end=point.front();
        }
        if(!std::isfinite(end.x) || !std::isfinite(end.y) || end.x<1 || end.x>binary.cols-2 ||
            end.y<0 || end.y>binary.rows-1) return target;
        const cv::Point pixel(cvRound(end.x),cvRound(end.y));
        if(!white(previous,pixel)) {target.reason=RingArcReason::Blocked;return target;}
        if(reached) {target.reason=RingArcReason::Ready;target.point=end;return target;}
        remaining-=length;previous=pixel;
    }
    target.reason=RingArcReason::TooShort;
    return target;
}
namespace
{
std::size_t drawable_border_size(const BorderTrace& border)
{
    // 只有失效全部来自左右画外才展示完整轮廓；真正无效区仍在首次I处截断。
    return border.frame_edge_samples > 0 && border.frame_edge_samples == border.invalid_samples ?
        border.points.size() : observed_border_size(border);
}
}
void draw_detected_corners(cv::Mat& image, const std::vector<cv::Point2f>& points,
    const std::vector<BorderTurn>& corners, const std::vector<CornerType>& types,
    bool left_side)
{
    if (image.empty() || image.type() != CV_8UC3 || types.size() != corners.size()) return;
    const bool small = image.cols == 160;
    const double font = small ? 0.25 : 0.35;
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
        cv::circle(image, pixel, small ? 2 : 4, color, small ? 1 : 2, cv::LINE_8);
        int baseline = 0;
        const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font, 1, &baseline);
        const cv::Point text(std::max(0, std::min(pixel.x + 6, image.cols - size.width - 1)),
            std::max(size.height + 1, std::min(pixel.y - 6, image.rows - baseline - 1)));
        cv::putText(image, label, text, cv::FONT_HERSHEY_SIMPLEX, font, cv::Scalar(0), small ? 2 : 3);
        cv::putText(image, label, text, cv::FONT_HERSHEY_SIMPLEX, font, color, 1);
    }
}

void draw_guidance_path(cv::Mat& image,
                        const BorderTrace& left, const BorderTrace& right, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance)
{
    const int target_y = guidance.result.target_y;
    if (image.empty() || image.type() != CV_8UC3) return;
    const auto draw = [&](const auto& points, const cv::Scalar& color, std::size_t count, bool center = false)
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
            if (center && vehicle_occluded(pixel.x, pixel.y, image.size())) { pixels.clear(); continue; }
            pixels.push_back(pixel);
        }
        if (pixels.size() > 1) cv::polylines(image, pixels, false, color, 1, cv::LINE_8);
        else if (pixels.size() == 1) image.at<cv::Vec3b>(pixels.front()) = cv::Vec3b(color[0], color[1], color[2]);
    };
    if (guidance.path_source == PathSource::CrossStraight ||
        (guidance.result.valid && guidance.result.source == PathSource::CrossStraight))
    {
        draw(cross.trace.left, cv::Scalar(255, 0, 255), cross.trace.left.size());
        draw(cross.trace.right, cv::Scalar(255, 255, 0), cross.trace.right.size());
    }
    else
    {
        for (const auto* border : {&left, &right})
        {
            if (border->stop_reason == BorderStopReason::InvalidSeed) continue;
            const auto count = drawable_border_size(*border);
            draw(border->points, border == &left ? cv::Scalar(255, 0, 255) : cv::Scalar(255, 255, 0), count);
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto p = border->points[i];
                if (p.y >= 0 && p.y < image.rows && (p.x == 0 || p.x == image.cols - 1))
                    image.at<cv::Vec3b>(p) = p.y % 4 < 2 ? cv::Vec3b(0,165,255) : cv::Vec3b(0,0,0);
            }
        }
    }
    const cv::Scalar green(0, 255, 0);
    if (!guidance.center.empty()) draw(guidance.center, green, guidance.center.size(), true);
    else if (guidance.result.valid) switch (guidance.result.source)
    {
    case PathSource::ObservedPair:
        draw(observed.center, green, observed.center.size(), true);
        break;
    case PathSource::CrossStraight: draw(cross.trace.center, green, cross.trace.center.size(), true); break;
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
bool center_occluded(cv::Point p, cv::Size size)
{
    // 三点白色核验窗口碰到遮挡也不可观测；不把它算作道路证据。
    return vehicle_occluded(p.x - 1, p.y, size) || vehicle_occluded(p.x, p.y, size) ||
           vehicle_occluded(p.x + 1, p.y, size);
}

bool white_connection(const cv::Mat& binary, cv::Point from, cv::Point to, bool check_width = true)
{
    for (int dx = -1; dx <= 1; ++dx)
        if (check_width && (vehicle_occluded(to.x + dx, to.y, binary.size()) ||
            road_pixel_at(binary, to.x + dx, to.y) != kRoadWhite)) return false;
    cv::LineIterator pixels(binary, from, to, 8);
    for (int i = 0; i < pixels.count; ++i, ++pixels)
        if (vehicle_occluded(pixels.pos().x, pixels.pos().y, binary.size()) || **pixels != kRoadWhite) return false;
    return true;
}

void connect_meeting(const cv::Mat& binary, const StartLine& start,
                     const BorderTrace& left, const BorderTrace& right,
                     const DebugConfig& config, GuidancePath& path, int top_y)
{
    if (left.stop_reason != BorderStopReason::MetOther ||
        right.stop_reason != BorderStopReason::MetOther || left.points.empty() || right.points.empty() ||
        left.points.front() != cv::Point(start.left_x,start.y) ||
        right.points.front() != cv::Point(start.right_x,start.y) ||
        (!left.frame_edge_samples && !right.frame_edge_samples) ||
        drawable_border_size(left) != left.points.size() ||
        drawable_border_size(right) != right.points.size()) return;
    const auto l = left.points.back(), r = right.points.back();
    if (std::abs(l.x-r.x) >= 2 || std::abs(l.y-r.y) >= 2) return;
    const cv::Point2f end = (cv::Point2f(l) + cv::Point2f(r)) * 0.5f;
    const bool seed_bridge = path.center.size() < 3;
    if (seed_bridge && path.result.valid) return; // 不替换已经有效的短中线。
    // 无现成中线时，以起扫白段中点兜底；不把画框当作实测赛道宽度。
    const cv::Point2f from = seed_bridge ?
        cv::Point2f((start.left_x+start.right_x)*0.5f,start.y) : path.center.back();
    const int last_y = static_cast<int>(std::ceil(end.y));
    if (last_y < top_y || last_y >= from.y || end.x < 0 || end.x > binary.cols - 1) return;
    std::vector<cv::Point2f> extension;
    extension.reserve(static_cast<std::size_t>(from.y-last_y+1));
    cv::Point previous(static_cast<int>(std::lround(from.x)), static_cast<int>(from.y));
    bool visible = !seed_bridge;
    for (int y = previous.y - (seed_bridge ? 0 : 1); y >= last_y; --y)
    {
        const float x = from.x + (from.y-y) / (from.y-end.y) * (end.x-from.x);
        const cv::Point pixel(static_cast<int>(std::lround(x)), y);
        if (!visible && center_occluded(pixel,binary.size())) continue; // 只裁近端已知遮挡。
        if (!visible) { previous = pixel; visible = true; }
        // 封口相遇点本身可不足3像素宽，但固定前瞻行始终要求三点白色核验。
        const bool check_width = y != last_y || y == path.result.target_y;
        if (x < (check_width ? 1 : 0) || x > binary.cols - (check_width ? 2 : 1) ||
            std::abs(pixel.x-previous.x) > config.max_shift ||
            !white_connection(binary, previous, pixel, check_width)) break;
        // 与普通中线一致，碰黑只终止；不能丢弃此前已核验且可能覆盖前瞻的前缀。
        extension.emplace_back(x, static_cast<float>(y));
        previous = pixel;
    }
    if (extension.empty()) return;
    if (seed_bridge)
    {
        if (extension.size() < 3) return;
        path.center = std::move(extension);
    }
    else
    {
        path.direction_prefix_size = path.center.size();
        path.center.insert(path.center.end(), extension.begin(), extension.end());
    }
    path.path_source = PathSource::EdgeMeeting;
    path.reason = "EDGE_MEETING";
    auto& result = path.result;
    result.valid_rows = static_cast<int>(path.center.size());
    for (const auto p : path.center)
        if (p.y == path.result.target_y)
        {
            result.valid = result.target_found = true;
            result.center_x2 = static_cast<int>(std::lround(2*p.x));
            result.deviation_x2 = result.center_x2-binary.cols;
            result.source = PathSource::EdgeMeeting;
            result.left_visible = result.right_visible = false;
            result.road_width = 0;
            break;
        }
}

GuidancePath paired_path(const cv::Mat& binary, const StartLine& start, const RoadTrace& trace,
                        const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp)
{
    GuidancePath output;
    output.result.frame = frame; output.result.timestamp_ms = timestamp;
    output.result.target_y = (start.y - config.lookahead);
    const auto count = std::min({trace.left.size(), trace.right.size(), trace.center.size()});
    if (!count) return output;
    if (trace.left.front() != cv::Point(start.left_x, start.y) ||
        trace.right.front() != cv::Point(start.right_x, start.y)) return output;
    int last = -1;
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto l = trace.left[i], r = trace.right[i], c = trace.center[i];
        const int y = start.y - i;
        if (l.y != y || r.y != y || c.y != y || l.x <= 0 || l.x >= binary.cols - 1 ||
            r.x <= 0 || r.x >= binary.cols - 1 || l.x > r.x ||
            r.x - l.x + 1 < config.min_width || c.x != (l.x + r.x) / 2) break;
        const cv::Point pixel((l.x + r.x + 1) / 2, y);
        if (center_occluded(pixel, binary.size())) { output.center.clear(); last = -1; continue; }
        const cv::Point previous = last >= 0 ? cv::Point(
            (trace.left[last].x + trace.right[last].x + 1) / 2, y + 1) : pixel;
        if (std::abs(pixel.x - previous.x) > config.max_shift ||
            !white_connection(binary, previous, pixel)) break;
        output.center.emplace_back(static_cast<float>(pixel.x), static_cast<float>(y));
        last = i;
    }
    if (last < 0) return output;
    output.path_source = PathSource::ObservedPair;
    if (output.center.front().y >= (start.y - config.lookahead) && output.center.back().y <= (start.y - config.lookahead))
        output.result = make_vision_result(trace, start, start.y - (start.y - config.lookahead), binary.cols, frame, timestamp);
    output.result.valid_rows = static_cast<int>(output.center.size());
    output.reason = output.result.valid ? "OBSERVED_PAIR" : "TARGET_MISSING";
    return output;
}

}

BorderTrace select_guidance_border(const GuidanceBorder& border, cv::Size size)
{
    BorderTrace segment;
    auto count = observed_border_size(border.raw);
    for (std::size_t i = 0; i < count; ++i)
        if (vehicle_occluded(border.raw.points[i].x, border.raw.points[i].y, size)) { count = i; break; }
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
        if (distance > 25 * image_scale(size.width) * image_scale(size.width)) return {}; // 滤波角应在原轮廓5像素以内，否则不推断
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

GuidancePath make_normal_guidance(const cv::Mat& binary, const StartLine& start,
                         const BorderTrace& segment, bool left_side,
                         const cv::Mat& H, const cv::Mat& inverse,
                         const DebugConfig& config, std::uint64_t frame,
                         std::uint64_t timestamp, int top_y,float road_width_mm)
{
    GuidancePath output;
    output.result.frame = frame; output.result.timestamp_ms = timestamp;
    output.result.target_y = (start.y - config.lookahead);
    const auto ground = project_border_to_ground(segment, H,
        cv::Rect(0, top_y, binary.cols, start.y - top_y + 1), binary.size());
    const auto center = ground_path_to_image(make_ground_centerline(
        process_ground_border(ground), road_width_mm, left_side), inverse, binary.size());
    if (center.size() < 3) return output;
    // 允许法线近端落在起始行下方；只使用它与有效ROI相交的连续部分。
    const int near_y = std::min(start.y, static_cast<int>(std::floor(center.front().y)));
    std::size_t index = 0;
    float target_x = -1;
    for (int y = near_y; y >= top_y; --y)
    {
        float x = -1;
        if (!sample_border_row(center, index, y, x)) break;
        if (x < 1 || x > binary.cols - 2) break;
        const cv::Point pixel(static_cast<int>(std::lround(x)), y);
        if (center_occluded(pixel, binary.size())) { output.center.clear(); target_x = -1; continue; }
        cv::Point previous = pixel;
        if (!output.center.empty())
        {
            previous = cv::Point(static_cast<int>(std::lround(output.center.back().x)), y + 1);
            if (std::abs(x - output.center.back().x) > config.max_shift) break;
        }
        // 遇到黑块/无效区在近侧终止，不跳过坏行再接后面的白段。
        if (!white_connection(binary, previous, pixel)) break;
        output.center.emplace_back(x, static_cast<float>(y));
        if (y == (start.y - config.lookahead)) target_x = x;
    }
    if (output.center.empty()) return {};
    // 遮挡不算可见支持；以车头上方近端为参考，保留3/4覆盖要求。
    const int visible_near = std::min(start.y, image_y(kVehicleTopY,binary.rows) - 1);
    if (output.center.front().y < visible_near - (visible_near - (start.y - config.lookahead)) / 4) return {};
    output.path_source = left_side ? PathSource::LeftNormal : PathSource::RightNormal;
    output.reason = "TARGET_MISSING";
    output.result.valid_rows = static_cast<int>(output.center.size());
    if (target_x < 0) return output;
    auto& result = output.result;
    result.valid = result.target_found = true;
    result.center_x2 = static_cast<int>(std::lround(2 * target_x));
    result.deviation_x2 = result.center_x2 - binary.cols;
    // 只知道一侧及其法线中线，不伪造另一侧的实测可见性或实测像素路宽。
    result.source = left_side ? PathSource::LeftNormal : PathSource::RightNormal;
    output.reason = left_side ? "LEFT_NORMAL" : "RIGHT_NORMAL";
    return output;
}

void GuidancePredictor::update(const cv::Mat& binary, const StartLine& start,
    const CrossStraightPath& cross, const DebugConfig& config, GuidancePath& path, int top_y)
{
    const auto& result = path.result;
    if (binary.type() != CV_8UC1 || !supported_image_size(binary.size()) ||
        !valid_debug_config(config, binary.rows) || !start.valid || start.y >= binary.rows ||
        top_y < 0 || result.target_y < top_y || result.target_y != start.y - config.lookahead ||
        !result.frame || !result.timestamp_ms)
    { *this = GuidancePredictor{}; return; }
    const bool discontinuity = frame_ && (result.frame <= frame_ || result.timestamp_ms <= timestamp_ ||
        result.timestamp_ms - timestamp_ > 500);
    frame_ = result.frame; timestamp_ = result.timestamp_ms;
    if (discontinuity || result.valid) return;
    const bool known_cross = path.path_source == PathSource::CrossStraight && cross.candidate &&
        (cross.reason == CrossReason::Ready || cross.reason == CrossReason::UpperExtension);
    if ((!known_cross && (cross.candidate || cross.phase != CrossPhase::Normal ||
                         cross.reason != CrossReason::NoCorners)) || path.center.size() < 3 ||
        (std::strcmp(path.reason, "TARGET_MISSING") && std::strcmp(path.reason, "EDGE_MEETING"))) return;
    const std::size_t count = path.path_source == PathSource::EdgeMeeting && path.direction_prefix_size ?
        path.direction_prefix_size : path.center.size();
    if (count < 3 || count > path.center.size()) return;
    const auto end = path.center[count-1];
    if (!std::isfinite(end.x) || !std::isfinite(end.y) || end.x < 1 || end.x > binary.cols - 2 ||
        end.y != std::floor(end.y) ||
        end.y > start.y || end.y <= result.target_y) return;
    // 使用末端12原生行，过端点的最小二乘直线；不重扫、不使用历史预测作新证据。
    double numerator = 0, denominator = 0;
    std::size_t fit_count = 0;
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto p = path.center[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 1 || p.x > binary.cols - 2 ||
            p.y != std::floor(p.y) || p.y < top_y || p.y > start.y ||
            (i && (path.center[i-1].y != p.y + 1 ||
                   std::abs(path.center[i-1].x-p.x) > config.max_shift))) return;
        const cv::Point pixel(static_cast<int>(std::lround(p.x)), static_cast<int>(p.y));
        const auto q = i ? path.center[i-1] : p;
        if (!white_connection(binary, {static_cast<int>(std::lround(q.x)),static_cast<int>(q.y)}, pixel)) return;
        if (p.y - end.y > 12 * binary.rows / 120) continue;
        const double dy = p.y - end.y;
        numerator += dy * (p.x - end.x); denominator += dy * dy;
        ++fit_count;
    }
    if (fit_count < 3 || denominator <= 0) return;
    const double slope = numerator / denominator;
    const double target_x = end.x + slope * (result.target_y - end.y);
    if (!std::isfinite(target_x)) return;
    const auto direction_only = [&] {
        const int span = 6 * binary.rows / 120;
        const int visible_near = std::min(start.y,image_y(kVehicleTopY,binary.rows)-1);
        if (known_cross || (path.path_source==PathSource::EdgeMeeting && !path.direction_prefix_size) ||
            path.center.front().y < visible_near -
            (visible_near-result.target_y)/4 || path.center.front().y-end.y < span) return;
        // 急弯使用更局部的末端切线；不要求整段弯曲中线接近一条直线。
        double n=0,d=0;
        for(std::size_t i=0;i<count;++i)
        {
            const auto p=path.center[i];
            if(p.y-end.y > span) continue;
            const double dy=p.y-end.y;
            n+=dy*(p.x-end.x); d+=dy*dy;
        }
        if(d<=0) return;
        const double direction=n/d;
        for (std::size_t i=0;i<count;++i)
        {
            const auto p=path.center[i];
            if (p.y-end.y <= span &&
                std::abs(p.x-(end.x+direction*(p.y-end.y))) > 2*binary.rows/120.0) return;
        }
        // ponytail: 图像切线仅换算参考行的有界等效偏差，不冒充地面曲率或可走的延长线。
        const double equivalent_x=std::max(1.0,std::min(double(binary.cols-2),
            end.x+direction*(result.target_y-end.y)));
        path.center.resize(count);
        path.path_source=PathSource::TrendPrediction;
        path.reason="DIRECTION_ONLY";
        path.result.valid=true; path.result.target_found=false;
        path.result.center_x2=static_cast<int>(std::lround(2*equivalent_x));
        path.result.deviation_x2=path.result.center_x2-binary.cols;
        path.result.source=PathSource::TrendPrediction;
        path.result.left_visible=path.result.right_visible=false;
        path.result.road_width=0;
        path.result.valid_rows=static_cast<int>(count);
    };
    if (target_x < 1 || target_x > binary.cols - 2) { direction_only(); return; }
    cv::Point previous(static_cast<int>(std::lround(end.x)), static_cast<int>(end.y));
    std::vector<cv::Point2f> extension;
    extension.reserve(static_cast<std::size_t>(end.y - result.target_y));
    bool outside_road = false;
    for (int y = previous.y - 1; y >= result.target_y; --y)
    {
        const float x = static_cast<float>(end.x + slope * (y - end.y));
        const cv::Point pixel(static_cast<int>(std::lround(x)), y);
        if (std::abs(pixel.x - previous.x) > config.max_shift) return;
        if (outside_road || !white_connection(binary, previous, pixel))
        {
            // 离开可见道路后直到参考行须连续为黑；中途黑块后又入白、未知区均拒绝。
            if (road_pixel_at(binary,pixel.x,pixel.y)!=kRoadBlack) return;
            for(int dx=-1;dx<=1;++dx)
                if(road_pixel_at(binary,pixel.x+dx,pixel.y)==kRoadInvalid ||
                    vehicle_occluded(pixel.x+dx,pixel.y,binary.size())) return;
            outside_road = true;
        }
        if (!outside_road) extension.emplace_back(x, y);
        previous = pixel;
    }
    if (outside_road) { direction_only(); return; }
    path.center.resize(count);
    path.center.insert(path.center.end(), extension.begin(), extension.end());
    path.path_source = PathSource::TrendPrediction;
    path.reason = "CENTER_EXTEND";
    path.result.valid = path.result.target_found = true;
    path.result.center_x2 = static_cast<int>(std::lround(2 * target_x));
    path.result.deviation_x2 = path.result.center_x2 - binary.cols;
    path.result.source = PathSource::TrendPrediction;
    path.result.left_visible = path.result.right_visible = false;
    path.result.road_width = 0;
    path.result.valid_rows = static_cast<int>(path.center.size());
}

GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp, int top_y)
{
    GuidancePath output;
    output.result.frame = frame; output.result.timestamp_ms = timestamp;
    if (binary.type() != CV_8UC1 || !supported_image_size(binary.size()) ||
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
    if (!valid_debug_config(config, binary.rows))
    {
        GuidancePath invalid;
        invalid.result.frame = frame; invalid.result.timestamp_ms = timestamp;
        invalid.result.target_y = config.lookahead > 0 ? binary.rows - 1 - config.bottom_skip - config.lookahead : -1;
        invalid.reason = "BAD_INPUT";
        return invalid;
    }
    auto output = select_guidance_path(binary, start, observed, cross, config, frame, timestamp, top_y);
    output.result.target_y = (start.y - config.lookahead);
    if (std::strcmp(output.reason, "BAD_INPUT") == 0) return output;
    if (cross.candidate && (start.y - config.lookahead) <= cross.entry_y &&
        (cross.reason == CrossReason::Ready || cross.reason == CrossReason::UpperExtension) &&
        !cross.trace.left.empty() && !cross.trace.right.empty())
    {
        // 十字近端可以是上角延伸线，不要求与原始种子同X；仍逐行核验完整白色通道。
        auto bridge_start = start;
        bridge_start.left_x = cross.trace.left.front().x;
        bridge_start.right_x = cross.trace.right.front().x;
        auto bridge = paired_path(binary, bridge_start, cross.trace, config, frame, timestamp);
        if (!bridge.center.empty())
        {
            bridge.path_source = PathSource::CrossStraight;
            if (bridge.result.valid) bridge.result.source = PathSource::CrossStraight;
            bridge.result.left_visible = bridge.result.right_visible = false;
            bridge.reason = bridge.result.valid ?
                (cross.reason == CrossReason::Ready ? "CROSS_4PT" : "CROSS_EXIT") : "TARGET_MISSING";
        }
        return bridge;
    }
    if (std::strcmp(output.reason, "CROSS_WAIT") == 0 && cross.reason == CrossReason::NoUpper)
    {
        // Unknown不升级为十字下角，只作近端截止点；两侧首拐点前的实测双边仍可用。
        int entry_y = top_y;
        for (const auto* border : {&left, &right})
        {
            if (border->corners.empty() || border->corners.size() != border->types.size() ||
                (border->types.front() != CornerType::Lower && border->types.front() != CornerType::Unknown) ||
                border->corners.front().point_index >= border->path.size()) return output;
            const auto p = border->path[border->corners.front().point_index];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x <= 0 || p.x >= binary.cols - 1 ||
                p.y < top_y || p.y > start.y) return output;
            entry_y = std::max(entry_y, static_cast<int>(std::ceil(p.y)));
        }
        auto approach = paired_path(binary, start, observed, config, frame, timestamp);
        while (!approach.center.empty() && approach.center.back().y <= entry_y) approach.center.pop_back();
        if (!approach.result.valid || approach.center.empty() || approach.center.back().y > approach.result.target_y)
        {
            approach.result = output.result;
            approach.reason = "CROSS_WAIT"; // 可画近端前缀，但预测不能借此前缀越过未知出口。
        }
        approach.result.valid_rows = static_cast<int>(approach.center.size());
        return approach;
    }
    if (output.result.source == PathSource::CrossStraight ||
        std::strcmp(output.reason, "CROSS_WAIT") == 0 ||
        (std::strcmp(output.reason, "CENTER_BLOCKED") == 0 && cross.candidate)) return output;
    auto pair = paired_path(binary, start, observed, config, frame, timestamp);
    if (pair.result.valid) return pair;
    // 原远目标不成立时，只保留已核验的近端连续前缀，不跨黑区取后段。
    if (output.result.valid) output.reason = "NO_PAIR";
    output.result.valid = false; output.result.source = PathSource::None;
    const auto fallback = [&]() {
        auto selected = !pair.center.empty() ? pair : output;
        connect_meeting(binary,start,left.raw,right.raw,config,selected,top_y);
        return selected;
    };
    if (H.type() != CV_64FC1 || H.size() != cv::Size(3, 3) || !cv::checkRange(H) ||
        inverse.type() != CV_64FC1 || inverse.size() != cv::Size(3, 3) || !cv::checkRange(inverse))
        return fallback();
    const auto l = select_guidance_border(left, binary.size()), r = select_guidance_border(right, binary.size());
    const auto reaches_target = [&](const BorderTrace& segment, int target_y) {
        const int visible_near = std::min(start.y, image_y(kVehicleTopY,binary.rows) - 1);
        if (segment.points.size() < 3 ||
            segment.points.front().y < visible_near - (visible_near - target_y) / 4) return false;
        return std::any_of(segment.points.begin(), segment.points.end(),
            [&](cv::Point p) { return p.y <= target_y; });
    };
    bool use_left = reaches_target(l, start.y - config.lookahead),
         use_right = reaches_target(r, start.y - config.lookahead);
    // 固定目标不可达时仍可生成唯一可信侧的近端中线，但绝不缩短控制前瞻。
    if (!use_left && !use_right)
    {
        use_left = reaches_target(l, std::min(start.y, image_y(kVehicleTopY,binary.rows) - 1));
        use_right = reaches_target(r, std::min(start.y, image_y(kVehicleTopY,binary.rows) - 1));
    }
    // ponytail: 只处理唯一可信侧；两侧都能覆盖却配对失败时，不用单边绕过原保护。
    if (use_left == use_right) return fallback();
    auto single = make_normal_guidance(binary, start, use_left ? l : r, use_left,
        H, inverse, config, frame, timestamp, top_y);
    auto selected = single.result.valid || (!single.center.empty() && (pair.center.empty() ||
        single.center.back().y < pair.center.back().y)) ? std::move(single) : fallback();
    connect_meeting(binary, start, left.raw, right.raw, config, selected, top_y);
    return selected;
}
}
