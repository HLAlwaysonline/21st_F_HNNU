#include "vision.hpp"

#include <cstdlib>

namespace vision
{
//========根据轨迹和起始线生成路径结果=========
VisionResult make_vision_result(
    const RoadTrace& trace, const StartLine& start,
    int lookahead, int image_width,
    std::uint64_t frame, std::uint64_t timestamp_ms)
    {
        VisionResult result;
        result.frame = frame;
        result.timestamp_ms = timestamp_ms;
        result.valid_rows = static_cast<int>(trace.center.size());
        if (!start.valid || lookahead < 0 || image_width <= 0) return result;

        result.target_y = start.y - lookahead;
        if (result.target_y < 0 ||
            trace.left.size() <= static_cast<std::size_t>(lookahead) ||
            trace.right.size() <= static_cast<std::size_t>(lookahead) ||
            trace.center.size() <= static_cast<std::size_t>(lookahead))
            return result;

        const cv::Point& left = trace.left[lookahead];
        const cv::Point& right = trace.right[lookahead];
        const cv::Point& center = trace.center[lookahead];
        if (left.y != result.target_y || right.y != result.target_y ||
            center.y != result.target_y ||
            left.x < 0 || right.x >= image_width || left.x > right.x)
            return result;

        // 前面的坐标和数组检查通过，说明找到了前瞻行数据。
        result.target_found = true;
        result.road_width = right.x - left.x + 1;

        // 白段碰到图像边缘时，无法确认真实赛道边界。
        result.left_visible = left.x > 0;
        result.right_visible = right.x < image_width - 1;

        // 当前阶段要求两侧边界都在画面内。
        if (!result.left_visible || !result.right_visible)
        {
            return result; // valid 保持 false，不生成可用偏差
        }

        // 两侧均未碰边，沿用当前的中点和偏差计算。
        result.center_x2 = left.x + right.x;
        result.deviation_x2 = result.center_x2 - image_width;
        result.valid = true;
        result.source = PathSource::ObservedPair;
        return result;
    }
//========分析轨迹质量=========
TraceQuality analyze_trace_quality(
    const RoadTrace& trace,
    int image_width,
    int width_step_limit)
    {
        TraceQuality result;

        if (image_width <= 0 ||
            width_step_limit < 0 ||
            trace.left.empty() ||
            trace.left.size() != trace.right.size())
        {
            return result;
        }

        int previous_width = 0;

        for (std::size_t i = 0; i < trace.left.size(); ++i)
        {
            const cv::Point& left = trace.left[i];
            const cv::Point& right = trace.right[i];

            // 左右点必须属于同一行，并且坐标合法。
            if (left.y < 0 ||
                left.y != right.y ||
                left.x < 0 ||
                right.x >= image_width ||
                left.x > right.x)
            {
                return TraceQuality{};
            }

            // 碰到画面边缘时，无法确认真实赛道边界在哪里。
            if (left.x == 0)
            {
                ++result.left_clipped_rows;
            }

            if (right.x == image_width - 1)
            {
                ++result.right_clipped_rows;
            }

            const int width = right.x - left.x + 1;

            // 第一行没有上一行，从第二个点开始比较。
            if (i > 0)
            {
                const int width_step =
                    std::abs(width - previous_width);

                if (width_step > width_step_limit)
                {
                    ++result.width_jump_rows;
                }

                if (width_step > result.max_width_step)
                {
                    result.max_width_step = width_step;
                    result.max_width_step_y = left.y;
                }
            }

            previous_width = width;
        }

        result.input_ok = true;
        return result;
    }
} // namespace vision
    