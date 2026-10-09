#include "vision.hpp"

namespace vision
{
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

    result.valid = true;
    result.center_x2 = left.x + right.x;
    result.deviation_x2 = result.center_x2 - image_width;
    result.road_width = right.x - left.x + 1;
    return result;
}
} // namespace vision
