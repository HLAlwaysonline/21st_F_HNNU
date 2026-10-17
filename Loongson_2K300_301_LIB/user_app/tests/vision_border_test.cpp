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
    std::cout << "PASS: paired borders, ROI, meeting, clipping and input guards\n";
}
