#include "vision.hpp"

#include <cassert>
#include <iostream>

int main()
{
    vision::StartLine start{true, 189, 100, 220};
    vision::RoadTrace trace;
    for (int row = 0; row <= 65; ++row)
    {
        const int y = 189 - row;
        trace.left.emplace_back(100, y);
        trace.right.emplace_back(219, y);
        trace.center.emplace_back(159, y);
    }

    auto result = vision::make_vision_result(trace, start, 65, 320, 42, 123456);
    assert(result.valid && result.frame == 42 && result.timestamp_ms == 123456);
    assert(result.source == vision::PathSource::ObservedPair);
    assert(result.target_y == 124 && result.center_x2 == 319);
    assert(result.deviation_x2 == -1 && result.road_width == 120);
    assert(result.valid_rows == 66);

    trace.right.back().x = 221;
    result = vision::make_vision_result(trace, start, 65, 320, 43, 123457);
    assert(result.valid && result.deviation_x2 == 1);

    trace.right.pop_back();
    result = vision::make_vision_result(trace, start, 65, 320, 44, 123458);
    assert(!result.valid && result.target_y == 124 && result.valid_rows == 66);

    trace.right.emplace_back(221, 124);
    trace.center.back().y = 123;
    result = vision::make_vision_result(trace, start, 65, 320, 44, 123458);
    assert(!result.valid);

    start.valid = false;
    result = vision::make_vision_result(trace, start, 65, 320, 45, 123459);
    assert(!result.valid && result.target_y == -1);
    std::cout << "PASS: board path validity and half-pixel deviation\n";
}
