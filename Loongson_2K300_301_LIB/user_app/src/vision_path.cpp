#include "vision.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace vision
{
std::vector<cv::Point2f> process_border(
    const BorderTrace& border, int filter_window, float spacing)
{
    if (border.points.empty() || border.stop_reason == BorderStopReason::InvalidSeed ||
        filter_window < 1 || filter_window > 31 || filter_window % 2 == 0 ||
        !std::isfinite(spacing) || spacing < 1.0f)
        return {};

    std::vector<cv::Point2f> smooth;
    smooth.reserve(border.points.size());
    for (const auto& p : border.points)
        smooth.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));

    // Nx1、双通道浮点矩阵：只沿点序列滤波，不模糊整幅灰度图。
    cv::Mat filtered;
    cv::blur(cv::Mat(smooth), filtered, cv::Size(1, filter_window),
             cv::Point(-1, -1), cv::BORDER_REPLICATE);
    filtered.copyTo(smooth);
    // 起始行和终止位置不因滤波缩进；最后一个采样间隔允许小于 spacing。
    smooth.front() = cv::Point2f(border.points.front());
    smooth.back() = cv::Point2f(border.points.back());

    std::vector<cv::Point2f> output{smooth.front()};
    float remaining = spacing;
    for (std::size_t i = 1; i < smooth.size(); ++i)
    {
        cv::Point2f a = smooth[i - 1];
        const cv::Point2f b = smooth[i];
        float length = std::hypot(b.x - a.x, b.y - a.y);
        while (length >= remaining && length > 1e-5f)
        {
            a += (b - a) * (remaining / length);
            output.push_back(a);
            // 原始步长至多 sqrt(2)，spacing>=1；异常输入不能无限扩张。
            if (output.size() > 2 * border.points.size() + 1)
                return {};
            length = std::hypot(b.x - a.x, b.y - a.y);
            remaining = spacing;
        }
        remaining -= length;
    }
    if (std::hypot(output.back().x - smooth.back().x,
                   output.back().y - smooth.back().y) > 1e-4f)
        output.push_back(smooth.back());
    return output;
}

namespace
{
// 保留轮廓顺序，只取首次向上经过该行的交点；不能按 y 排序挑选回绕后的重复交点。
// 两种点类型共享插值：原始点判断碰边，浮点采样点提供滤波后的坐标。
template<class Point>
bool sample_row(const std::vector<Point>& points, std::size_t& index, int y, float& x)
{
    constexpr float epsilon = 1e-4f;
    while (index < points.size())
    {
        const auto& a = points[index];
        if (!std::isfinite(static_cast<float>(a.x)) ||
            !std::isfinite(static_cast<float>(a.y))) return false;
        if (std::abs(static_cast<float>(a.y) - y) < epsilon)
        {
            x = a.x;
            return true;
        }
        if (index + 1 == points.size()) return false;
        const auto& b = points[index + 1];
        if (!std::isfinite(static_cast<float>(b.x)) ||
            !std::isfinite(static_cast<float>(b.y))) return false;
        if (b.y < a.y && y <= a.y && y >= b.y)
        {
            const float ratio = (static_cast<float>(a.y) - y) / (a.y - b.y);
            x = a.x + ratio * (b.x - a.x);
            return true;
        }
        ++index;
    }
    return false;
}
}

RoadTrace make_road_trace(
    const BorderTrace& raw_left, const BorderTrace& raw_right,
    const std::vector<cv::Point2f>& left, const std::vector<cv::Point2f>& right,
    const StartLine& start, int image_width, const DebugConfig& config)
{
    // ponytail: 同行中点只兼容当前输出；标定后改为单侧法线中线/选线，不做丢线恢复。
    RoadTrace trace;
    if (!start.valid || start.y < 0 || image_width <= 0 ||
        start.left_x < 0 || start.right_x >= image_width || start.left_x >= start.right_x ||
        config.min_width < 1 || config.max_shift < 0 ||
        raw_left.stop_reason == BorderStopReason::InvalidSeed ||
        raw_right.stop_reason == BorderStopReason::InvalidSeed ||
        raw_left.points.empty() || raw_right.points.empty() || left.empty() || right.empty())
        return trace;

    // 禁止缺失起始行却跳到远处继续输出；旧接口按 start.y-y 作为行下标。
    if (raw_left.points.front() != cv::Point(start.left_x, start.y) ||
        raw_right.points.front() != cv::Point(start.right_x, start.y) ||
        std::abs(left.front().x - start.left_x) > 1e-4f ||
        std::abs(right.front().x - start.right_x) > 1e-4f ||
        std::abs(left.front().y - start.y) > 1e-4f ||
        std::abs(right.front().y - start.y) > 1e-4f)
        return trace;

    std::size_t li = 0, ri = 0, raw_li = 0, raw_ri = 0;
    double previous_center = (start.left_x + start.right_x) / 2.0;
    for (int y = start.y; y >= 0; --y)
    {
        float lx, rx, raw_lx, raw_rx;
        if (!sample_row(left, li, y, lx) || !sample_row(right, ri, y, rx) ||
            !sample_row(raw_left.points, raw_li, y, raw_lx) ||
            !sample_row(raw_right.points, raw_ri, y, raw_rx) ||
            !std::isfinite(lx) || !std::isfinite(rx) ||
            lx < 0 || rx < 0 || lx > image_width - 1 || rx > image_width - 1 ||
            raw_lx < 0 || raw_rx < 0 ||
            raw_lx >= image_width || raw_rx >= image_width)
            break;

        // 平滑不能把碰边的原始观测变成“边界可见”；现有失效保护继续保留。
        const int l = raw_lx <= 0 ? 0 : static_cast<int>(std::lround(lx));
        const int r = raw_rx >= image_width - 1 ? image_width - 1 :
                      static_cast<int>(std::lround(rx));
        const double center = (l + r) / 2.0;
        if (r - l + 1 < config.min_width ||
            std::abs(center - previous_center) > config.max_shift)
            break;
        trace.left.emplace_back(l, y);
        trace.right.emplace_back(r, y);
        trace.center.emplace_back((l + r) / 2, y);
        previous_center = center;
    }
    return trace;
}
}
