#include "vision.hpp"
#include <cstdlib>

namespace vision
{
StartLine find_start_line(const cv::Mat& binary, int bottom_skip, int min_width)
{
    StartLine result;
    // 锚点来自本车固定的320像素相机，不在其他分辨率上猜测车头位置。
    if (binary.empty() || binary.type() != CV_8UC1 || binary.cols != 320 ||
        bottom_skip < 0 || bottom_skip >= binary.rows || min_width < 1 || min_width > binary.cols)
        return result;
    result.y = binary.rows - 1 - bottom_skip;
    int left = 138, right = 182;
    // 锚点可刚好落在车头黑像素上：先沿指定方向到达白区，再找该白区外缘。
    while (left > 0 && road_pixel_at(binary, left, result.y) == kRoadBlack) --left;
    while (right < binary.cols - 1 && road_pixel_at(binary, right, result.y) == kRoadBlack) ++right;
    const int left_pixel = road_pixel_at(binary, left, result.y);
    const int right_pixel = road_pixel_at(binary, right, result.y);
    if ((left_pixel != kRoadWhite && right_pixel != kRoadWhite) ||
        (left_pixel != kRoadWhite && left_pixel != kRoadBlack) ||
        (right_pixel != kRoadWhite && right_pixel != kRoadBlack)) return result;
    // 若某侧一直到画边仍全黑，其边点保留在黑色画边，八邻域会标记InvalidSeed；
    // 另一侧仍可独立跟踪。不是把画边当作实测白边。
    while (left > 0 && road_pixel_at(binary, left - 1, result.y) == kRoadWhite) --left;
    while (right < binary.cols - 1 && road_pixel_at(binary, right + 1, result.y) == kRoadWhite) ++right;
    // 只接受白区外的黑色或画外；无效像素不能冒充真实黑边。
    if ((left > 0 && road_pixel_at(binary, left - 1, result.y) != kRoadBlack) ||
        (right < binary.cols - 1 && road_pixel_at(binary, right + 1, result.y) != kRoadBlack) ||
        right - left + 1 < min_width) return result;
    result.valid = true;
    result.left_x = left; result.right_x = right;
    return result;
}

void trace_borders(const cv::Mat& binary, const StartLine& start,
    BorderTrace& left, BorderTrace& right, int top_y, int max_steps)
{
    left = BorderTrace{};
    right = BorderTrace{};
    if (binary.empty() || binary.type() != CV_8UC1 || !start.valid || max_steps <= 0 ||
        &left == &right || top_y < 0 || top_y > start.y || start.y >= binary.rows ||
        start.left_x < 0 || start.right_x >= binary.cols || start.left_x > start.right_x)
        return;

    // 完整八邻域环：上、右上、右、右下、下、左下、左、左上。
    // 左侧顺时针、右侧逆时针，从外侧黑邻点起寻找黑→白跳变。
    const cv::Point step[8] = {{0,-1},{1,-1},{1,0},{1,1},
                              {0,1},{-1,1},{-1,0},{-1,-1}};
    struct Walker { int back; bool active; } walkers[2] = {{6, false}, {2, false}};
    BorderTrace* traces[2] = {&left, &right};
    const cv::Point seeds[2] = {{start.left_x,start.y},{start.right_x,start.y}};
    const auto upper_reason = top_y == 0 ? BorderStopReason::ReachedTop : BorderStopReason::ReachedLimit;
    // 同一像素可沿不同方向经过；只有有向状态重复才判环，允许180度回折。
    std::vector<std::uint16_t> visited(
        static_cast<std::size_t>(start.y - top_y + 1) * binary.cols, 0);
    const auto index_of = [&](cv::Point p) {
        return static_cast<std::size_t>(p.y - top_y) * binary.cols + p.x;
    };
    const auto pixel = [&](cv::Point p) {
        return p.y < top_y || p.y > start.y ? kRoadInvalid : road_pixel_at(binary, p.x, p.y);
    };
    for (int side = 0; side < 2; ++side)
    {
        const auto outside = seeds[side] + step[walkers[side].back];
        if (pixel(seeds[side]) != kRoadWhite || pixel(outside) == kRoadWhite) continue;
        traces[side]->points.push_back(seeds[side]);
        visited[index_of(seeds[side])] |= 1u << (side * 8 + walkers[side].back);
        walkers[side].active = start.y > top_y;
        if (!walkers[side].active) traces[side]->stop_reason = upper_reason;
    }
    bool met = false;
    const auto grow = [&](int side) {
        auto& walker = walkers[side];
        auto& trace = *traces[side];
        const cv::Point point = trace.points.back();
        const int direction = side == 0 ? 1 : -1;
        int previous = walker.back;
        for (int i = 1; i <= 8; ++i)
        {
            const int neighbour = (walker.back + direction * i + 16) % 8;
            const cv::Point next = point + step[neighbour];
            if (next.y > start.y)
            { trace.stop_reason = BorderStopReason::BelowStart; walker.active = false; return; }
            if (next.y < top_y)
            { trace.stop_reason = upper_reason; walker.active = false; return; }
            if (pixel(next) != kRoadWhite)
            { previous = neighbour; continue; }
            const cv::Point outside = point + step[previous];
            const cv::Point back_step = outside - next;
            int back = 0;
            while (back < 8 && step[back] != back_step) ++back;
            if (back == 8) break;
            auto& states = visited[index_of(next)];
            const std::uint16_t state = 1u << (side * 8 + back);
            if (states & state)
            { trace.stop_reason = BorderStopReason::TurnLimit; walker.active = false; return; }
            if (pixel(outside) == kRoadInvalid)
            {
                ++trace.invalid_samples;
                trace.invalid_side_indices.push_back(trace.points.size() - 1);
            }
            trace.points.push_back(next);
            met = (states & (side == 0 ? 0xff00u : 0x00ffu)) != 0;
            states |= state;
            walker.back = back;
            if (next.y == top_y) { trace.stop_reason = upper_reason; walker.active = false; }
            return;
        }
        trace.stop_reason = BorderStopReason::TurnLimit;
        walker.active = false;
    };
    for (int round = 0; round < max_steps && (walkers[0].active || walkers[1].active); ++round)
    {
        for (int side = 0; side < 2; ++side)
        {
            if (!walkers[side].active) continue;
            grow(side);
            if (!met && !left.points.empty() && !right.points.empty())
            {
                const auto delta = left.points.back() - right.points.back();
                met = std::abs(delta.x) <= 1 && std::abs(delta.y) <= 1;
            }
            if (met)
            { left.stop_reason = right.stop_reason = BorderStopReason::MetOther; return; }
        }
    }
    for (int side = 0; side < 2; ++side)
        if (walkers[side].active) traces[side]->stop_reason = BorderStopReason::StepLimit;
}

std::size_t observed_border_size(const BorderTrace& border)
{
    if (border.invalid_side_indices.empty())
        return border.invalid_samples == 0 ? border.points.size() : 0;
    const std::size_t first = border.invalid_side_indices.front();
    return first < border.points.size() ? first : 0;
}
} // namespace vision
