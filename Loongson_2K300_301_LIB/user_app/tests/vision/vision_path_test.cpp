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

    // 不按Y反向截断正常回头弯；无效位置为空时行为不变。
    assert(observed_border_size(returning) == returning.points.size());
    assert(returning_path.back() == cv::Point2f(4, 3));

    // 侧方越界后即使重回画内，也不能把尾段混入滤波、拐点和中线。
    auto uncertain = border({{3,6},{2,5},{1,4},{0,3},{0,2},{1,1},{2,2},{3,3}});
    uncertain.invalid_samples = 2;
    uncertain.invalid_side_indices = {3, 4};
    const auto prefix = border({{3,6},{2,5},{1,4}});
    assert(observed_border_size(uncertain) == 3);
    assert(process_border(uncertain) == process_border(prefix));
    view = make_road_trace(uncertain, right, process_border(uncertain), rp,
                           start, 12, config);
    assert(view.center.size() == 3);
    assert(!make_vision_result(view, start, 3, 12, 1, 0).valid);
    uncertain.points.back() = cv::Point(500, -10000);
    assert(process_border(uncertain) == process_border(prefix));
    uncertain.invalid_side_indices = {0};
    assert(process_border(uncertain).empty());
    uncertain.invalid_side_indices.clear();
    assert(process_border(uncertain).empty()); // 有失效计数却无位置时不能猜测可靠前缀。
    uncertain.invalid_side_indices = {999};
    assert(observed_border_size(uncertain) == 0);

    // 平滑抬起碰边坐标，也不能改变原始边界的丢失判定。
    const auto clipped = border({{1,6},{0,5},{1,4},{1,3},{1,2},{1,1},{1,0}});
    StartLine clipped_start{true, 6, 1, 8};
    view = make_road_trace(clipped, right, process_border(clipped), rp,
                           clipped_start, 12, config);
    assert(view.left[1].x == 0);
    const auto clipped_result = make_vision_result(view, clipped_start, 1, 12, 1, 0);
    assert(clipped_result.target_found && !clipped_result.valid && !clipped_result.left_visible);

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
    assert(make_road_trace(left, right, bad_point, rp, start, 12, config).center.empty());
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
    const auto turn_straight = calculate_border_turns(
    {{0, 9}, {0, 6}, {0, 3}, {0, 0}}, 1);// 直线

    const auto turn_right = calculate_border_turns(
        {{0, 6}, {0, 3}, {3, 3}, {6, 3}}, 1);// 右转

    const auto turn_left = calculate_border_turns(
        {{0, 6}, {0, 3}, {-3, 3}, {-6, 3}}, 1);// 左转

    assert(turn_straight.size() == 1 &&
        std::abs(turn_straight[0].angle_deg) < 0.01f);

    assert(turn_right.size() == 1 &&
        std::abs(turn_right[0].angle_deg - 90.0f) < 0.01f);

    assert(turn_left.size() == 1 &&
        std::abs(turn_left[0].angle_deg + 90.0f) < 0.01f);

    assert(calculate_border_turns({}).empty());
    const std::vector<BorderTurn> corner_responses = 
    {
    {10, -85.0f},
    {12, -100.0f},
    {14, -90.0f},
    {40, -95.0f},
    {60, 100.0f}
    };

    const auto corner_left =
        find_corner_candidates(corner_responses, true);

    const auto corner_right =
        find_corner_candidates(corner_responses, false);

    assert(corner_left.size() == 2 &&
        corner_left[0].point_index == 12 &&
        corner_left[1].point_index == 40);

    assert(corner_right.size() == 1 &&
        corner_right[0].point_index == 60);

    const auto corner_plateau = find_corner_candidates(
        {{5, -90.0f}, {6, -90.0f}, {7, -90.0f}}, true);

    assert(corner_plateau.size() == 1 &&
        corner_plateau[0].point_index == 5);

    assert(find_corner_candidates({}, true).empty());
    const BorderTurn corner_probe{1, -90.0f};

    const std::vector<cv::Point2f> lower_shape = {
        {20, 29}, {20, 26}, {17, 26}, {14, 26}
    };

    const std::vector<cv::Point2f> upper_shape = {
        {20, 29}, {23, 29}, {23, 26}, {23, 23}
    };

    assert(classify_corner(lower_shape, corner_probe, 1)
        == CornerType::Lower);

    assert(classify_corner(upper_shape, corner_probe, 1)
        == CornerType::Upper);

    assert(classify_corner({}, corner_probe, 1)
        == CornerType::Invalid);
        const auto batch_types = classify_corners(
    lower_shape, {corner_probe, {999, -90.0f}}, 1);

    assert(batch_types.size() == 2);
    assert(batch_types[0] == CornerType::Lower);
    assert(batch_types[1] == CornerType::Invalid);

    assert(classify_corners(lower_shape, {}, 1).empty());
    // 斜入下角只放宽到55度；80度转折检测、上角45度及十字入口仍独立核验。
    const auto angled_corner = [](double near_deg, double far_deg) {
        const double radians = 3.14159265358979323846 / 180.0;
        const cv::Point2f near(3 * std::sin(near_deg * radians),
                               -3 * std::cos(near_deg * radians));
        const cv::Point2f far(3 * std::sin(far_deg * radians),
                              -3 * std::cos(far_deg * radians));
        const cv::Point2f a(20, 29), b = a + near, c = b + near;
        return std::vector<cv::Point2f>{a, b, c, c + far};
    };
    for (float sign : {-1.0f, 1.0f})
    {
        const auto slanted = angled_corner(sign * 50, -sign * 50);
        const auto candidates = find_corner_candidates(
            calculate_border_turns(slanted, 1), sign > 0);
        assert(candidates.size() == 1);
        assert(classify_corner(slanted, candidates.front(), 1) == CornerType::Lower);
        assert(classify_corner(angled_corner(sign * 54.9, -sign * 70), corner_probe, 1)
            == CornerType::Lower);
        assert(classify_corner(angled_corner(sign * 55.1, -sign * 70), corner_probe, 1)
            == CornerType::Unknown);
        assert(classify_corner(angled_corner(sign * 90, -sign * 50), corner_probe, 1)
            == CornerType::Unknown);
        assert(classify_corner(angled_corner(sign * 90, -sign * 40), corner_probe, 1)
            == CornerType::Upper);
    }
    std::cout << "PASS: path, turns and corner candidates\n";
}
