#include "vision.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

namespace
{
vision::BorderTrace border(std::initializer_list<cv::Point> points)
{
    vision::BorderTrace result;
    result.points = points;
    result.stop_reason = vision::BorderStopReason::ReachedTop;
    return result;
}
}

int main()
{
    using namespace vision;
    const auto left = border({{3,6},{3,5},{3,4},{3,3},{3,2},{3,1},{3,0}});
    const auto right = border({{8,6},{8,5},{8,4},{8,3},{8,2},{8,1},{8,0}});
    const auto lp = process_border(left);
    const auto rp = process_border(right);
    assert(lp.size() == 3 && rp.size() == 3);
    for (std::size_t i = 0; i < lp.size(); ++i)
        assert(lp[i].x == 3 && lp[i].y == 6 - 3 * static_cast<int>(i));

    StartLine start{true, 6, 3, 8};
    DebugConfig config;
    config.min_width = 1;
    auto view = make_road_trace(left, right, lp, rp, start, 12, config);
    assert(view.center.size() == 7);
    for (std::size_t i = 0; i < view.center.size(); ++i)
        assert(view.center[i].y == 6 - static_cast<int>(i));
    const auto path = make_vision_result(view, start, 2, 12, 42, 123);
    assert(path.valid && path.target_y == 4 && path.center_x2 == 11);
    assert(path.deviation_x2 == -1 && path.frame == 42);
    assert(diagnose_elements(view, start, config).valid_rows == 7);

    // 短尾保留终点，重复点不除零；5点均值降低轮廓锯齿。
    auto short_tail = process_border(border({{3,5},{3,4},{3,3},{3,2},{3,1}}));
    assert(short_tail.size() == 3 && short_tail.back().y == 1);
    auto repeated = process_border(border({{3,6},{3,6},{3,6}}));
    assert(repeated.size() == 1 && repeated.front().y == 6);
    auto noisy = process_border(border({{3,6},{4,5},{3,4},{4,3},{3,2},{4,1},{3,0}}), 5, 1);
    assert(noisy.front().x == 3 && noisy.back().x == 3);
    for (const auto& p : noisy) assert(p.x < 3.7f && std::isfinite(p.y));
    auto diagonal = process_border(border({{1,3},{2,2},{3,1},{4,0}}), 1, 2);
    assert(diagonal.size() == 4);
    assert(std::abs(std::hypot(diagonal[1].x-diagonal[0].x,
                               diagonal[1].y-diagonal[0].y) - 2) < 1e-4);

    // 局部回折允许继续，但重复行取第一次交点，不能跳到后面的重复分支。
    const auto returning = border({{3,6},{3,5},{3,4},{4,5},{4,4},{4,3}});
    const auto returning_path = process_border(returning, 1, 1);
    view = make_road_trace(returning, right, returning_path, rp, start, 12, config);
    assert(view.center.size() == 4 && view.left[1].x == 3 && view.left[2].x == 3);
    assert(view.left.back().x == 4 && view.left.back().y == 3);

    // 平滑抬起碰边坐标，也不能改变原始边界的丢失判定。
    const auto clipped = border({{1,6},{0,5},{1,4},{1,3},{1,2},{1,1},{1,0}});
    StartLine clipped_start{true, 6, 1, 8};
    view = make_road_trace(clipped, right, process_border(clipped), rp,
                           clipped_start, 12, config);
    assert(view.left[1].x == 0);
    const auto clipped_result = make_vision_result(view, clipped_start, 1, 12, 1, 0);
    assert(clipped_result.target_found && !clipped_result.valid && !clipped_result.left_visible);
    assert(analyze_trace_quality(view, 12, 20).left_clipped_rows == 1);

    const auto jumping = border({{3,6},{8,5},{8,4}});
    config.max_shift = 1;
    view = make_road_trace(jumping, right, process_border(jumping, 1, 1), rp,
                           start, 12, config);
    assert(view.center.size() == 1);
    config.max_shift = 35;
    config.min_width = 7;
    assert(make_road_trace(left, right, lp, rp, start, 12, config).center.empty());
    config.min_width = 1;
    assert(make_road_trace(left, right, {}, rp, start, 12, config).center.empty());
    auto bad_origin = lp;
    bad_origin.front().y -= 1;
    assert(make_road_trace(left, right, bad_origin, rp, start, 12, config).center.empty());
    auto bad_point = lp;
    bad_point[1].y = std::numeric_limits<float>::quiet_NaN();
    assert(make_road_trace(left, right, bad_point, rp, start, 12, config).center.size() == 1);
    auto invalid = left;
    invalid.stop_reason = BorderStopReason::InvalidSeed;
    assert(process_border(invalid).empty());
    assert(process_border(border({{3,6}})).size() == 1);
    assert(process_border(BorderTrace{}).empty());
    assert(process_border(left, 4).empty());
    assert(process_border(left, 0).empty());
    assert(process_border(left, 5, 0).empty());
    assert(process_border(left, 5, std::numeric_limits<float>::infinity()).empty());
    assert(process_border(border({{3,6},{3,-10000}}), 1, 1).empty());
    std::cout << "PASS: contour filtering/resampling, row view, clipping and validity guards\n";
}
