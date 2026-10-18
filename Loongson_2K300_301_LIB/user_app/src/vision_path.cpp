#include "vision.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace vision
{
// 处理轮廓点，滤除噪声、重复点和过密采样；返回浮点坐标。
std::vector<cv::Point2f> process_border
        (const BorderTrace& border, 
    int filter_window,
    float spacing)
    {
        const std::size_t count = observed_border_size(border);
        if (count == 0 || border.stop_reason == BorderStopReason::InvalidSeed ||
            filter_window < 1 || filter_window > 31 || filter_window % 2 == 0 ||
            !std::isfinite(spacing) || spacing < 1.0f)
            return {};

        std::vector<cv::Point2f> smooth;
        smooth.reserve(count);
        // 先截可靠前缀再滤波，避免画面边框/回绕段影响前面的真实路边。
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto& p = border.points[i];
            smooth.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
        }

        // Nx1、双通道浮点矩阵：只沿点序列滤波，不模糊整幅灰度图。
        cv::Mat filtered;
        cv::blur(cv::Mat(smooth), filtered, cv::Size(1, filter_window),
                cv::Point(-1, -1), cv::BORDER_REPLICATE);
        filtered.copyTo(smooth);
        // 起始行和终止位置不因滤波缩进；最后一个采样间隔允许小于 spacing。
        smooth.front() = cv::Point2f(border.points.front());
        smooth.back() = cv::Point2f(border.points[count - 1]);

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
                if (output.size() > 2 * count + 1)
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
// 计算轮廓转角
std::vector<BorderTurn> calculate_border_turns(
            const std::vector<cv::Point2f>& points,
            int gap)
        {
            std::vector<BorderTurn> turns;

            if (gap < 1 || points.size() < 4)
                return turns;

            const std::size_t step = static_cast<std::size_t>(gap);

            // 必须能够取到 i、i+step、i+2*step、i+3*step。
            if (step > (points.size() - 1) / 3)
                return turns;

            turns.reserve(points.size() - 3 * step);

            constexpr double kRadToDeg =
                180.0 / 3.14159265358979323846;

            for (std::size_t i = 0;
                i + 3 * step < points.size();
                ++i)
            {
                const auto& a = points[i];
                const auto& b = points[i + step];
                const auto& c = points[i + 2 * step];
                const auto& d = points[i + 3 * step];

                // 比较近处 AB 与远处 CD 的方向。
                const double ux = static_cast<double>(b.x) - a.x;
                const double uy = static_cast<double>(b.y) - a.y;
                const double vx = static_cast<double>(d.x) - c.x;
                const double vy = static_cast<double>(d.y) - c.y;

                // 非法坐标或零长度方向不能参与角度计算。
                if (!std::isfinite(ux) || !std::isfinite(uy) ||
                    !std::isfinite(vx) || !std::isfinite(vy) ||
                    std::hypot(ux, uy) < 1e-4 ||
                    std::hypot(vx, vy) < 1e-4)
                {
                    continue;
                }

                const double cross = ux * vy - uy * vx;
                const double dot = ux * vx + uy * vy;

                BorderTurn turn;

                // 记录检测窗口中部附近的点。
                turn.point_index = i + step + step / 2;

                turn.angle_deg = static_cast<float>(
                    std::atan2(cross, dot) * kRadToDeg);

                turns.push_back(turn);
            }

            return turns;
        }
//- 同一处拐弯可能连续产生多个大角度，只留下附近最强的响应。
std::vector<BorderTurn> find_corner_candidates(
    const std::vector<BorderTurn>& turns,
    bool left_side,
    float threshold_deg,
    int suppress_radius)
    {
        std::vector<BorderTurn> corners;

        if (!std::isfinite(threshold_deg) ||
            threshold_deg <= 0 || threshold_deg > 180 ||
            suppress_radius < 1)
            return corners;

        // 后面的邻域搜索要求下标严格递增。
        for (std::size_t i = 1; i < turns.size(); ++i)
        {
            if (turns[i].point_index <= turns[i - 1].point_index)
                return corners;
        }

        const auto radius =
            static_cast<std::size_t>(suppress_radius);

        // 把需要寻找的转角方向统一换成正分数。
        const auto score = [left_side](const BorderTurn& turn)
        {
            return left_side ? -turn.angle_deg : turn.angle_deg;
        };

        // ponytail: 小窗口局部极大值；扩大抑制窗口后再评估线性算法。
        for (std::size_t i = 0; i < turns.size(); ++i)
        {
            const float value = score(turns[i]);

            if (!std::isfinite(value) ||
                value <= threshold_deg || value > 180)
                continue;

            std::size_t begin = i;

            while (begin > 0 &&
                turns[i].point_index -
                    turns[begin - 1].point_index <= radius)
            {
                --begin;
            }

            bool is_peak = true;

            for (std::size_t j = begin; j < turns.size(); ++j)
            {
                if (j > i &&
                    turns[j].point_index -
                        turns[i].point_index > radius)
                    break;

                const float other = score(turns[j]);

                if (!std::isfinite(other) || other > 180)
                    continue;

                // 附近有更强响应，就不保留当前点。
                // 同样强时，保留下标较小的那个。
                if (other > value || (other == value && j < i))
                {
                    is_peak = false;
                    break;
                }
            }

            if (is_peak)
                corners.push_back(turns[i]);
        }

        return corners;
    }

// 参考方向0度表示图像向上，正值向右旋转。
CornerType classify_corner(
    const std::vector<cv::Point2f>& points,
    const BorderTurn& corner,
    int gap,
    float forward_heading_deg)
        {
            if (gap < 1 || points.size() < 4 ||
                !std::isfinite(corner.angle_deg) ||
                std::abs(corner.angle_deg) > 180 ||
                !std::isfinite(forward_heading_deg) ||
                std::abs(forward_heading_deg) > 180)
                return CornerType::Invalid;

            const auto step = static_cast<std::size_t>(gap);

            if (step > (points.size() - 1) / 3)
                return CornerType::Invalid;

            // point_index 原来记录在窗口中间，先恢复窗口起点。
            const std::size_t offset = step + step / 2;

            if (corner.point_index < offset)
                return CornerType::Invalid;

            const std::size_t first = corner.point_index - offset;

            if (first > points.size() - 1 - 3 * step)
                return CornerType::Invalid;

            // 当前重采样约3px；改变采样间距时需同步调整。
            constexpr double kMaxSampleStep = 4.5;

            for (std::size_t j = first; j <= first + 3 * step; ++j)
            {
                if (!std::isfinite(points[j].x) ||
                    !std::isfinite(points[j].y))
                    return CornerType::Invalid;

                if (j > first)
                {
                    const double distance = std::hypot(
                        static_cast<double>(points[j].x) -
                            points[j - 1].x,
                        static_cast<double>(points[j].y) -
                            points[j - 1].y);

                    if (distance < 1e-4 || distance > kMaxSampleStep)
                        return CornerType::Invalid;
                }
            }

            const auto& a = points[first];
            const auto& b = points[first + step];
            const auto& c = points[first + 2 * step];
            const auto& d = points[first + 3 * step];

            // 近处方向AB、远处方向CD。
            const double ux = static_cast<double>(b.x) - a.x;
            const double uy = static_cast<double>(b.y) - a.y;
            const double vx = static_cast<double>(d.x) - c.x;
            const double vy = static_cast<double>(d.y) - c.y;

            const double near_length = std::hypot(ux, uy);
            const double far_length = std::hypot(vx, vy);

            if (near_length < 1e-4 || far_length < 1e-4)
                return CornerType::Invalid;

            // ponytail: 图像参考方向仅作诊断，不代替标定或动态angle_save。
            const double radians =
                forward_heading_deg * (3.14159265358979323846 / 180.0);

            const double fx = std::sin(radians);
            const double fy = -std::cos(radians);

            constexpr double kCos45 = 0.7071067811865476;

            if ((ux * fx + uy * fy) / near_length > kCos45)
                return CornerType::Lower;

            if ((vx * fx + vy * fy) / far_length > kCos45)
                return CornerType::Upper;

            return CornerType::Unknown;
        }    

        std::vector<CornerType> classify_corners(
            const std::vector<cv::Point2f>& points,
            const std::vector<BorderTurn>& corners,
            int gap,
            float forward_heading_deg)
        {
            std::vector<CornerType> types;
            types.reserve(corners.size());

            for (const auto& corner : corners)
            {
                types.push_back(classify_corner(
                    points, corner, gap, forward_heading_deg));
            }

            return types;
        }
namespace
{
// 保留轮廓顺序，只取首次向上经过该行的交点；不能按 y 排序挑选回绕后的重复交点。
// 两种点类型共享插值：原始点判断碰边，浮点采样点提供滤波后的坐标。
template<class Point>
// 取 points[index] 和 points[index+1] 之间的交点；index 不会越界。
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
bool sample_border_row(const std::vector<cv::Point2f>& points,
                       std::size_t& index, int y, float& x)
{
    return sample_row(points, index, y, x);
}

// 供后续控制模块读取的单帧路径结果。无效时不使用偏差值。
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
