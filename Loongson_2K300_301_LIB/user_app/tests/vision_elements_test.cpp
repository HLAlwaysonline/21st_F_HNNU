#include "vision.hpp"

#include <cassert>
#include <iostream>

namespace
{
vision::RoadTrace sample(int near_left, int near_right,
                         int far_left, int far_right)
{
    vision::RoadTrace trace;
    for (int i = 0; i <= 65; ++i)
    {
        trace.left.emplace_back(near_left + (far_left - near_left) * i / 65,
                                189 - i);
        trace.right.emplace_back(near_right + (far_right - near_right) * i / 65,
                                 189 - i);
        trace.center.emplace_back((trace.left.back().x + trace.right.back().x) / 2,
                                  189 - i);
    }
    return trace;
}
}

int main()
{
    vision::DebugConfig config;
    assert(vision::valid_debug_config(config));
    assert(config.bottom_skip == 55 && config.lookahead == 54);
    config.bottom_skip = 0; // 通用行距协议边界，非正式入口的固定目标策略。
    config.lookahead = 189;
    assert(vision::valid_debug_config(config));
    config.lookahead = 190;
    assert(!vision::valid_debug_config(config));
    config.lookahead = 80;
    config.bottom_skip = 240;
    assert(!vision::valid_debug_config(config));
    config.bottom_skip = 50;
    config.lookahead = 190;
    assert(!vision::valid_debug_config(config));
    config.lookahead = 65;
    const vision::StartLine start{true, 189, 100, 220};
    assert(vision::diagnose_elements(sample(100, 220, 70, 250), start, config).candidate == 1);
    assert(vision::diagnose_elements(sample(100, 220, 70, 218), start, config).candidate == 2);
    assert(vision::diagnose_elements(sample(100, 220, 102, 250), start, config).candidate == 3);
    assert(vision::diagnose_elements(sample(100, 220, 125, 195), start, config).candidate == 0);
    vision::RoadTrace short_trace = sample(100, 220, 70, 250);
    short_trace.left.resize(10);
    assert(vision::diagnose_elements(short_trace, start, config).candidate == 4);
    std::cout << "PASS: board element diagnostics\n";
}
