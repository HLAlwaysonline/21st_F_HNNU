#include "vision.hpp"

#include <cstdlib>

namespace vision
{
//追踪轮廓
void trace_borders(
    const cv::Mat& binary, const StartLine& start,
    BorderTrace& left, BorderTrace& right,
    int top_y, int max_steps)
    {
        left = BorderTrace{};
        right = BorderTrace{};

        if (binary.empty() || binary.type() != CV_8UC1 ||
            !start.valid || max_steps <= 0 || &left == &right ||
            top_y < 0 || top_y > start.y || start.y >= binary.rows ||
            start.left_x < 0 || start.right_x >= binary.cols ||
            start.left_x > start.right_x)
        {
            return;
        }

        // 两侧各自保存朝向和转向累计，每次只推进一步。
        struct Walker
        {
            int direction = 0;
            int turn_balance = 0;
            bool active = false;
        } walkers[2];

        BorderTrace* traces[2] = {&left, &right};
        const cv::Point seeds[2] = {
            {start.left_x, start.y}, {start.right_x, start.y}
        };
        // 方向：0上、1右、2下、3左。
        const cv::Point step[4] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
        const BorderStopReason upper_reason = top_y == 0
            ? BorderStopReason::ReachedTop : BorderStopReason::ReachedLimit;

        // 标记1为左侧，标记2为右侧；避免绕到对方已走过的路径。
        std::vector<unsigned char> owners(
            static_cast<std::size_t>(start.y - top_y + 1) * binary.cols, 0);
        auto index_of = [&](cv::Point point)
        {
            return static_cast<std::size_t>(point.y - top_y) * binary.cols + point.x;
        };
        bool met = false;

        for (int side = 0; side < 2; ++side)
        {
            const int toward = side == 0 ? 3 : 1;
            const cv::Point outside = seeds[side] + step[toward];
            if (road_pixel_at(binary, seeds[side].x, seeds[side].y) != kRoadWhite ||
                road_pixel_at(binary, outside.x, outside.y) == kRoadWhite)
            {
                continue;
            }

            traces[side]->points.push_back(seeds[side]);
            owners[index_of(seeds[side])] |= side == 0 ? 1 : 2;
            walkers[side].active = seeds[side].y > top_y;
            if (!walkers[side].active)
                traces[side]->stop_reason = upper_reason;
        }

        // 左右共用理工的侧方、侧前方、正前方三邻域规则。
        auto grow_one = [&](int side)
        {
            Walker& walker = walkers[side];
            BorderTrace& trace = *traces[side];
            const cv::Point point = trace.points.back();
            const int toward = side == 0 ? 3 : 1;
            const int away = side == 0 ? 1 : 3;
            const int side_direction = (walker.direction + toward) % 4;
            const cv::Point side_point = point + step[side_direction];
            const cv::Point front = point + step[walker.direction];
            const cv::Point diagonal = side_point + step[walker.direction];
            const int side_value = road_pixel_at(binary, side_point.x, side_point.y);
            const int diagonal_value = road_pixel_at(binary, diagonal.x, diagonal.y);
            cv::Point next = point;

            if (side_value != kRoadWhite && diagonal_value == kRoadWhite)
            {
                next = diagonal;
                walker.direction = side_direction;
                --walker.turn_balance;
            }
            else if (side_value != kRoadWhite && diagonal_value != kRoadWhite &&
                    road_pixel_at(binary, front.x, front.y) == kRoadWhite)
            {
                next = front;
            }
            else
            {
                walker.direction = (walker.direction + away) % 4;
                ++walker.turn_balance;
            }

            if (std::abs(walker.turn_balance) >= 10)
            {
                trace.stop_reason = BorderStopReason::TurnLimit;
                walker.active = false;
                return;
            }
            if (next == point)
                return;
            if (next.y > start.y)
            {
                trace.stop_reason = BorderStopReason::BelowStart;
                walker.active = false;
                return;
            }

            trace.points.push_back(next);
            if (side_value == kRoadInvalid)
            {
                ++trace.invalid_samples;
                trace.invalid_side_indices.push_back(trace.points.size() - 2);
            }

            const unsigned char own_bit = side == 0 ? 1 : 2;
            const unsigned char other_bit = side == 0 ? 2 : 1;
            unsigned char& owner = owners[index_of(next)];
            if (owner & other_bit)
            {
                met = true;
                return;
            }
            owner |= own_bit;

            if (next.y <= top_y)
            {
                trace.stop_reason = upper_reason;
                walker.active = false;
            }
        };

        // ponytail: 固定轮流推进；如实测需要，再对齐参考的丢失计数优先调度。
        for (int round = 0; round < max_steps &&
            (walkers[0].active || walkers[1].active); ++round)
        {
            for (int side = 0; side < 2; ++side)
            {
                if (!walkers[side].active)
                    continue;
                grow_one(side);

                if (!met && !left.points.empty() && !right.points.empty())
                {
                    const cv::Point a = left.points.back();
                    const cv::Point b = right.points.back();
                    // 相邻也停止，避免对角移动错过相遇。
                    met = std::abs(a.x - b.x) <= 1 && std::abs(a.y - b.y) <= 1;
                }
                if (met)
                {
                    left.stop_reason = right.stop_reason = BorderStopReason::MetOther;
                    return;
                }
            }
        }

        for (int side = 0; side < 2; ++side)
            if (walkers[side].active)
                traces[side]->stop_reason = BorderStopReason::StepLimit;
    }

std::size_t observed_border_size(const BorderTrace& border)
    {
        if (border.invalid_side_indices.empty())
            return border.invalid_samples == 0 ? border.points.size() : 0;
        const std::size_t first = border.invalid_side_indices.front();
        return first < border.points.size() ? first : 0;
    }
} // namespace vision
