#include "vision.hpp"
#include <opencv2/imgproc.hpp>

#include <cassert>
#include <iostream>
#include <set>
#include <utility>

namespace
{
vision::StartLine make_start(int y, int left, int right)
{
    vision::StartLine start;
    start.valid = true;
    start.y = y;
    start.left_x = left;
    start.right_x = right;
    return start;
}
}

int main()
{
    using namespace vision;
    // 起扫恢复为跳过55行，在184行选择最宽连续白段，不再使用双锚点。
    cv::Mat bonnet(240, 320, CV_8UC1, cv::Scalar(0));
    bonnet.colRange(35, 271).setTo(255);
    bonnet(cv::Rect(139, 194, 43, 46)).setTo(0);
    const auto seed = find_start_line(bonnet, 55, 12);
    assert(seed.valid && seed.y == 184 && seed.left_x == 35 && seed.right_x == 270);
    auto split = bonnet.clone(); split.at<unsigned char>(184, 100) = kRoadInvalid;
    const auto wider = find_start_line(split, 55, 12);
    assert(wider.valid && wider.left_x == 101 && wider.right_x == 270);
    assert(!find_start_line(cv::Mat{}, 0, 12).valid);
    assert(!find_start_line(bonnet, -1, 12).valid);
    assert(!find_start_line(bonnet, 240, 12).valid);
    assert(!find_start_line(bonnet, 0, 0).valid);
    assert(!find_start_line(bonnet, 0, 321).valid);
    cv::Mat one_side(240, 320, CV_8UC1, cv::Scalar(0));
    one_side.colRange(180, 271).setTo(255);
    const auto partial = find_start_line(one_side, 0, 12);
    assert(partial.valid && partial.left_x == 180 && partial.right_x == 270);
    BorderTrace partial_left, partial_right;
    trace_borders(one_side, partial, partial_left, partial_right, 50);
    assert(!partial_left.points.empty() && !partial_right.points.empty());
    cv::Mat meeting(10, 10, CV_8UC1, cv::Scalar(0));
    meeting.colRange(4, 6).setTo(255);
    trace_borders(meeting, make_start(9,4,5), partial_left, partial_right, 0);
    assert(partial_left.stop_reason == BorderStopReason::MetOther &&
           partial_right.stop_reason == BorderStopReason::MetOther);
    assert(partial_left.points.size() == 1 && partial_right.points.size() == 1);
    BorderTrace left, right;
    cv::Mat sample(8, 12, CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < sample.rows; ++y)
        for (int x = 3; x < 9; ++x)
            sample.at<unsigned char>(y, x) = 255;

    // 直道必须沿两侧向上，不混成同一条轮廓。
    trace_borders(sample, make_start(6, 3, 8), left, right, 0);
    assert(left.points.size() == 7 && right.points.size() == 7);
    assert(left.stop_reason == BorderStopReason::ReachedTop);
    assert(right.stop_reason == BorderStopReason::ReachedTop);
    assert(left.invalid_side_indices.empty() && right.invalid_side_indices.empty());
    assert(observed_border_size(left) == left.points.size());
    for (const auto& point : left.points) assert(point.x == 3);
    for (const auto& point : right.points) assert(point.x == 8);

    trace_borders(sample, make_start(6, 3, 8), left, right, 3);
    assert(left.points.size() == 4 && right.points.size() == 4);
    assert(left.stop_reason == BorderStopReason::ReachedLimit);
    assert(right.stop_reason == BorderStopReason::ReachedLimit);
    assert(left.points.back().y == 3 && right.points.back().y == 3);
    // 右侧沿斜边需要更多步时，左侧不能一直抢先向上；等待仍受总轮数限制。
    cv::Mat uneven(30, 90, CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < 30; ++y)
        uneven.row(y).colRange(5, 25 + (29-y)*2).setTo(255);
    trace_borders(uneven, make_start(29,5,24), left, right, 0, 8);
    assert(std::abs(left.points.back().y - right.points.back().y) <= 1);
    assert(left.points.size() < right.points.size());
    assert(left.stop_reason == BorderStopReason::StepLimit && right.stop_reason == BorderStopReason::StepLimit);

    // 白色区域在远处闭合，两侧必须相遇停止，不能绕回起点。
    cv::Mat closed(20, 30, CV_8UC1, cv::Scalar(0));
    for (int y = 10; y < closed.rows; ++y)
        for (int x = 5; x <= 24; ++x)
            closed.at<unsigned char>(y, x) = 255;
    trace_borders(closed, make_start(18, 5, 24), left, right, 0);
    assert(left.stop_reason == BorderStopReason::MetOther);
    assert(right.stop_reason == BorderStopReason::MetOther);
    assert(left.points.back().y == 10 && right.points.back().y == 10);
    std::set<std::pair<int, int>> left_points;
    for (const auto& point : left.points) left_points.emplace(point.x, point.y);
    int shared = 0;
    for (const auto& point : right.points)
        if (left_points.count({point.x, point.y})) ++shared;
    assert(shared <= 1);

    cv::Mat clipped(20, 30, CV_8UC1, cv::Scalar(255));
    trace_borders(clipped, make_start(18, 0, 29), left, right, 5);
    assert(left.invalid_samples == 13 && right.invalid_samples == 13);
    assert(left.frame_edge_samples == 13 && right.frame_edge_samples == 13);
    assert(left.invalid_side_indices.size() == 13 && right.invalid_side_indices.size() == 13);
    assert(observed_border_size(left) == 0 && observed_border_size(right) == 0);
    for (std::size_t i = 0; i < left.invalid_side_indices.size(); ++i)
    {
        assert(left.invalid_side_indices[i] == i && right.invalid_side_indices[i] == i);
        assert(left.points[i].x == 0 && right.points[i].x == 29);
    }
    assert(left.stop_reason == BorderStopReason::ReachedLimit);
    assert(right.stop_reason == BorderStopReason::ReachedLimit);

    trace_borders(sample, make_start(6, 3, 8), left, right, 0, 1);
    assert(left.invalid_side_indices.empty() && right.invalid_side_indices.empty());
    assert(left.stop_reason == BorderStopReason::StepLimit);
    assert(right.stop_reason == BorderStopReason::StepLimit);
    trace_borders(sample, make_start(6, 3, 8), left, right, 7);
    assert(left.points.empty() && right.points.empty());
    trace_borders(cv::Mat{}, make_start(6, 3, 8), left, right, 0);
    assert(left.points.empty() && right.points.empty());
    trace_borders(sample, make_start(6, 4, 8), left, right, 0);
    assert(left.points.empty() && right.stop_reason == BorderStopReason::ReachedTop);
    trace_borders(sample, make_start(6, 3, 8), left, left, 0);
    assert(left.points.empty());

    // 完整处于画面内的180度回头弯不能因Y方向反转而被截断。
    cv::Mat hairpin(60, 80, CV_8UC1, cv::Scalar(0));
    cv::rectangle(hairpin, cv::Point(15, 10), cv::Point(65, 20), cv::Scalar(255), -1);
    cv::rectangle(hairpin, cv::Point(15, 10), cv::Point(25, 55), cv::Scalar(255), -1);
    cv::rectangle(hairpin, cv::Point(55, 10), cv::Point(65, 55), cv::Scalar(255), -1);
    trace_borders(hairpin, make_start(54, 55, 65), left, right, 0);
    assert(left.invalid_samples == 0 && right.invalid_samples == 0);
    assert(observed_border_size(left) == left.points.size());
    assert(observed_border_size(right) == right.points.size());
    bool folded_back = false;
    for (std::size_t i = 1; i < left.points.size(); ++i)
        folded_back = folded_back || left.points[i].y > left.points[i - 1].y;
    assert(folded_back);

    // 320×240：184起扫到50，固定目标130；不在被跳过的区域补搜。
    const DebugConfig config;
    assert(config.bottom_skip == 55 && config.lookahead == 54);
    cv::Mat full(240, 320, CV_8UC1, cv::Scalar(0));
    cv::rectangle(full, {80, 0}, {240, 239}, cv::Scalar(255), -1);
    const auto window = find_start_line(full, config.bottom_skip, config.min_width);
    assert(window.valid && window.y == 184 && window.left_x == 80 && window.right_x == 240);
    trace_borders(full, window, left, right, 50);
    assert(left.points.size() == 135 && right.points.size() == 135);
    for (const auto* edge : {&left, &right})
        for (const auto p : edge->points) assert(p.y >= 50 && p.y <= 184);
    const auto rows = make_road_trace(left, right, process_border(left),
        process_border(right), window, 320, config, kScanTopY);
    const auto result = make_vision_result(rows, window, config.lookahead, 320, 1, 1);
    assert(rows.center.size() == 135 && rows.center.back().y == 50);
    assert(result.valid && result.target_y == 130 && result.deviation_x2 == 0);
    // ROI之外即使全白、全黑或无效，也不能改变边界/丢失位置。
    for (int outside : {0, 125, 255})
    {
        auto changed = full.clone();
        changed.rowRange(0, 50).setTo(outside);
        changed.rowRange(185, 240).setTo(outside);
        BorderTrace l, r;
        trace_borders(changed, window, l, r, 50);
        assert(l.points == left.points && r.points == right.points);
        assert(l.invalid_side_indices == left.invalid_side_indices &&
               r.invalid_side_indices == right.invalid_side_indices);
    }
    std::cout << "PASS: paired borders, ROI, meeting, clipping and input guards\n";
}
