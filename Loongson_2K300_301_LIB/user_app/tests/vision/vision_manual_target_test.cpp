#include "vision_guidance.hpp"
#include <cassert>
#include <iostream>

int main()
{
    using namespace vision;
    cv::Mat binary(120, 160, CV_8UC1, cv::Scalar(0));
    binary.colRange(40, 121).setTo(255);
    const StartLine start{true, 92, 40, 120};
    RoadTrace observed;
    for (int y = 92; y >= 25; --y)
    {
        observed.left.emplace_back(40,y); observed.right.emplace_back(120,y);
        observed.center.emplace_back(80,y);
    }
    BorderTrace none;
    std::vector<cv::Point2f> points;
    std::vector<BorderTurn> turns;
    std::vector<CornerType> types;
    const GuidanceBorder missing{none, points, turns, types};
    auto config = camera_debug_config();
    for (int y : {25, 55, 70, 85})
    {
        config.lookahead = start.y - y;
        const auto path = select_guidance_path(binary, start, observed, {}, missing, missing,
            {}, {}, config, 1, 1, 25);
        assert(path.result.valid && path.result.target_y == y);
        assert(path.result.center_x2 == 160 && path.result.deviation_x2 == 0);
        assert(path.center.back().y == 25); // 前瞻改变采样行，不裁掉完整中线。
    }
    std::cout << "PASS: manual absolute target row is shared by every path consumer\n";
}
