#include "vision.hpp"

#include <algorithm>

namespace vision
{
DebugConfig camera_debug_config()
{
    DebugConfig c;
    c.bottom_skip=27; c.lookahead=27; c.min_width=6; c.max_shift=18;
    c.cross_expand=15; c.ring_expand=13; c.stable_limit=4;
    return c;
}
//========检查调试参数是否有效=========
bool valid_debug_config(const DebugConfig& c, int image_height)
    {
        return c.threshold >= 0 && c.threshold <= 255 &&
            c.bottom_skip >= 0 && c.bottom_skip < image_height &&
            c.min_width >= 1 && c.min_width <= image_height * 4 / 3 &&
            c.max_shift >= 1 && c.max_shift <= image_height * 4 / 3 &&
            c.lookahead >= 1 && c.lookahead < image_height - c.bottom_skip - image_y(kScanTopY,image_height) &&
            c.cross_expand >= 1 && c.cross_expand <= image_height * 4 / 3 &&
            c.ring_expand >= 1 && c.ring_expand <= image_height * 4 / 3 &&
            c.stable_limit >= 0 && c.stable_limit <= image_height * 4 / 3;
    }
//========在二值图像中查找起始线=========
ElementDiagnostic diagnose_elements(
    const RoadTrace& trace, const StartLine& start, const DebugConfig& c
    )
    {
        ElementDiagnostic result;
        result.start_y = start.y;
        result.valid_rows = static_cast<int>(trace.center.size());
        if (!start.valid) return result;
        result.start_left = start.left_x;
        result.start_right = start.right_x;
        result.target_y = start.y - c.lookahead;
        if (result.target_y < 0 ||
            trace.left.size() <= static_cast<std::size_t>(c.lookahead) ||
            trace.right.size() <= static_cast<std::size_t>(c.lookahead))
            return result;

        const cv::Point& left = trace.left[c.lookahead];
        const cv::Point& right = trace.right[c.lookahead];
        if (left.y != result.target_y || right.y != result.target_y)
            return result;
        result.target_left = left.x;
        result.target_right = right.x;
        // 向远处观察。普通透视赛道通常变窄；正值代表边界反常向外展开。
        result.left_expand = start.left_x - left.x;
        result.right_expand = right.x - start.right_x;
        result.candidate = 0;
        if (result.left_expand >= c.cross_expand &&
            result.right_expand >= c.cross_expand)
            result.candidate = 1;
        else if (result.left_expand >= c.ring_expand &&
                result.right_expand <= c.stable_limit)
            result.candidate = 2;
        else if (result.right_expand >= c.ring_expand &&
                result.left_expand <= c.stable_limit)
            result.candidate = 3;
        return result;
    }
} 
