#include "vision.hpp"

#include <cstdlib>

namespace vision
{
    //========在二值图像中查找起始线=========
    BorderTrace trace_border(
        const cv::Mat& binary,
        cv::Point seed,
        bool follow_left,
        int max_steps
        )
            {
                BorderTrace result;

                // 起点必须是合法的白色像素。
                if (max_steps <= 0 ||
                    road_pixel_at(binary, seed.x, seed.y) != kRoadWhite)
                {
                    return result;
                }

                // 方向编号：0上、1右、2下、3左。
                const cv::Point step[4] =
                {
                    {0, -1},
                    {1, 0},
                    {0, 1},
                    {-1, 0}
                };

                // 左边界向左贴边，右边界向右贴边。
                const int toward = follow_left ? 3 : 1;
                const int away = follow_left ? 1 : 3;

                // 初始朝上时，贴边的一侧不能也是白色。
                // 否则这个起点还在白段内部，不是对应的边界点。
                const cv::Point seed_side = seed + step[toward];

                if (road_pixel_at(binary, seed_side.x, seed_side.y)
                    == kRoadWhite)
                {
                    return result;
                }

                cv::Point point = seed;
                int direction = 0;
                int turn_balance = 0;

                result.points.push_back(point);

                for (int iteration = 0; iteration < max_steps; ++iteration)
                {
                    if (point.y == 0)
                    {
                        result.stop_reason = BorderStopReason::ReachedTop;
                        return result;
                    }

                    const int side_direction = (direction + toward) % 4;

                    const cv::Point side = point + step[side_direction];
                    const cv::Point front = point + step[direction];
                    const cv::Point diagonal = side + step[direction];

                    const int side_value =
                        road_pixel_at(binary, side.x, side.y);

                    const int diagonal_value =
                        road_pixel_at(binary, diagonal.x, diagonal.y);

                    cv::Point next = point;

                    if (side_value != kRoadWhite &&
                        diagonal_value == kRoadWhite)
                    {
                        // 侧方非白、侧前方白：向边界方向拐过去。
                        next = diagonal;
                        direction = side_direction;
                        --turn_balance;
                    }
                    else if (side_value != kRoadWhite &&
                            diagonal_value != kRoadWhite &&
                            road_pixel_at(binary, front.x, front.y)
                                == kRoadWhite)
                    {
                        // 侧方和侧前方非白，正前方白：直走。
                        next = front;
                    }
                    else
                    {
                        // 暂时无法移动，先背离边界转向，再重新判断。
                        direction = (direction + away) % 4;
                        ++turn_balance;
                    }

                    // 沿用参考工程的净转向累计保护思路。
                    if (std::abs(turn_balance) >= 10)
                    {
                        result.stop_reason = BorderStopReason::TurnLimit;
                        return result;
                    }

                    if (next != point)
                    {
                        // 不进入已经跳过的车头区域。
                        if (next.y > seed.y)
                        {
                            result.stop_reason = BorderStopReason::BelowStart;
                            return result;
                        }

                        point = next;
                        result.points.push_back(point);

                        // 无效区域可作为“非白侧方”继续贴边，
                        // 但必须记录，不能认为检测到了真实赛道边界。
                        if (side_value == kRoadInvalid)
                        {
                            ++result.invalid_samples;
                        }
                    }
                }

                result.stop_reason = point.y == 0
                    ? BorderStopReason::ReachedTop
                    : BorderStopReason::StepLimit;

                return result;
            }
}