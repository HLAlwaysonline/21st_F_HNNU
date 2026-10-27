#include "vision.hpp"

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
} // namespace vision
    