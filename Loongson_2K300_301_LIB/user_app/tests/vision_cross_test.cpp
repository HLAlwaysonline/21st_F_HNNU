#include "vision_cross.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace
{
using namespace vision;
int edge(int y, bool left, int offset = 0, float heading = 0)
{
    const float dy = 189 - y;
    return static_cast<int>(std::lround(160 + offset + heading * dy +
                                      (left ? -1 : 1) * (80 - 0.35f * dy)));
}
cv::Mat scene(int offset = 0, float heading = 0, bool cross = true)
{
    cv::Mat binary(240, 320, CV_8UC1, cv::Scalar(0));
    for (int y = 60; y < 240; ++y)
        binary.row(y).colRange(edge(y, true, offset, heading), edge(y, false, offset, heading) + 1).setTo(255);
    if (cross) binary.rowRange(105, 141).setTo(255);
    return binary;
}
struct Pipeline
{
    DebugConfig config;
    StartLine start;
    RoadTrace observed;
    CrossStraightPath cross;
    cv::Point2f left_corner, right_corner;
    Pipeline(const cv::Mat& image, int offset = 0, RingPhase phase = RingPhase::Normal)
    {
        start = {true, 189, edge(189, true, offset), edge(189, false, offset)};
        BorderTrace left, right;
        trace_borders(image, start, left, right, 60);
        const auto lp = process_border(left), rp = process_border(right);
        const auto lc = find_corner_candidates(calculate_border_turns(lp), true);
        const auto rc = find_corner_candidates(calculate_border_turns(rp), false);
        left_corner = cross_entry_corner(lp, lc, classify_corners(lp, lc));
        right_corner = cross_entry_corner(rp, rc, classify_corners(rp, rc));
        observed = make_road_trace(left, right, lp, rp, start, 320, config);
        cross = recover_cross_straight(image, start, observed, left_corner, right_corner, config, phase);
    }
    VisionResult result() const
    { return select_cross_result(cross, observed, start, config, 320, 42, 123456); }
};
}

int main()
{
    using namespace vision;
    const auto binary = scene();
    Pipeline centered(binary);
    std::cout << "cross pipeline: " << cross_reason_name(centered.cross.reason)
              << " L=" << centered.left_corner << " R=" << centered.right_corner << '\n';
    assert(centered.cross.reason == CrossReason::Ready);
    assert(centered.cross.candidate && centered.cross.exit_y <= 104);
    const auto result = centered.result();
    assert(result.valid && result.source == PathSource::CrossStraight);
    assert(result.frame == 42 && result.timestamp_ms == 123456 && result.target_y == 124);
    assert(!result.left_visible && !result.right_visible && std::abs(result.deviation_x2) <= 2);
    assert(!make_vision_result(centered.observed, centered.start, 65, 320, 42, 123456).valid);
    // 主循环使用同一个入口：FAULT不再伪装成NO_PAIR；真正入环仍不抢路。
    for (auto phase : {RingPhase::Normal, RingPhase::Approach, RingPhase::EntryGap, RingPhase::Fault})
    {
        Pipeline cross(binary, 0, phase);
        assert(cross.cross.reason == CrossReason::Ready && cross.result().valid);
        assert(cross.result().source == PathSource::CrossStraight);
    }
    for (auto phase : {RingPhase::Entering, RingPhase::Inside, RingPhase::Exiting, RingPhase::Recovering})
    {
        Pipeline ring(binary, 0, phase);
        assert(ring.cross.reason == CrossReason::RingActive);
        assert(!ring.cross.candidate && ring.cross.trace.center.empty());
        assert(ring.result().source != PathSource::CrossStraight);
    }
    Pipeline unknown(binary, 0, static_cast<RingPhase>(99));
    assert(unknown.cross.reason == CrossReason::BadInput && !unknown.result().valid);
    assert(std::string(cross_reason_name(CrossReason::RingActive)) == "RING_ACTIVE");
    for (std::size_t i = 1; i < centered.cross.trace.center.size(); ++i)
        assert(centered.cross.trace.center[i].y == centered.cross.trace.center[i - 1].y - 1);

    Pipeline angled(scene(20, 0.15f), 20);
    assert(angled.cross.reason == CrossReason::Ready && angled.result().valid);
    // 直行必须保持道路几何方向，不是强制图像中心或DEV=0。
    assert(angled.result().deviation_x2 > 40);
    auto staggered = binary.clone();
    staggered(cv::Rect(160, 141, 160, 20)).setTo(255);
    Pipeline offset_junction(staggered);
    assert(std::abs(offset_junction.left_corner.y - offset_junction.right_corner.y) > 12);
    assert(offset_junction.cross.reason == CrossReason::Ready && offset_junction.result().valid);
    Pipeline ordinary(scene(0, 0, false));
    assert(ordinary.cross.reason == CrossReason::NoCorners && !ordinary.cross.candidate);
    assert(ordinary.result().valid && ordinary.result().source == PathSource::ObservedPair);

    auto tee = binary.clone();
    tee.rowRange(0, 105).setTo(0);
    Pipeline no_exit(tee);
    assert(no_exit.cross.reason == CrossReason::NoExit && no_exit.cross.candidate);
    assert(!no_exit.result().valid);
    Pipeline fault_without_exit(tee, 0, RingPhase::Fault);
    assert(fault_without_exit.cross.reason == CrossReason::NoExit && !fault_without_exit.result().valid);
    // 前瞻还在路口前时不提前抛弃原来的可靠近处道路。
    no_exit.config.lookahead = 10;
    assert(no_exit.result().valid && no_exit.result().source == PathSource::ObservedPair);

    auto shifted = tee.clone();
    shifted(cv::Rect(20, 60, 50, 45)).setTo(255);
    Pipeline side_exit(shifted);
    assert(side_exit.cross.reason == CrossReason::NoExit && !side_exit.result().valid);
    auto short_exit = tee.clone();
    binary.rowRange(98, 105).copyTo(short_exit.rowRange(98, 105));
    Pipeline seven_rows(short_exit);
    assert(seven_rows.cross.reason == CrossReason::NoExit);

    auto obstacle = binary.clone();
    obstacle(cv::Rect(155, 122, 11, 5)).setTo(0);
    Pipeline blocked(obstacle);
    assert(blocked.cross.reason == CrossReason::Blocked && !blocked.result().valid);
    Pipeline fault_blocked(obstacle, 0, RingPhase::Fault);
    assert(fault_blocked.cross.reason == CrossReason::Blocked && !fault_blocked.result().valid);
    obstacle(cv::Rect(155, 122, 11, 5)).setTo(kRoadInvalid);
    Pipeline invalid_pixel(obstacle);
    assert(invalid_pixel.cross.reason == CrossReason::Blocked && !invalid_pixel.result().valid);

    cv::Mat white(240, 320, CV_8UC1, cv::Scalar(255));
    Pipeline all_white(white);
    assert(!all_white.result().valid && all_white.cross.reason != CrossReason::Ready);
    auto uncertain = recover_cross_straight(binary, centered.start, centered.observed,
        {100, 180}, {220, 180}, centered.config, RingPhase::Normal);
    assert(uncertain.reason == CrossReason::NoApproach && uncertain.candidate);
    assert(!select_cross_result(uncertain, centered.observed, centered.start, centered.config,
                                320, 44, 123458).valid);

    const auto bad = recover_cross_straight(cv::Mat(), centered.start, centered.observed,
        centered.left_corner, centered.right_corner, centered.config, RingPhase::Normal);
    assert(bad.reason == CrossReason::BadInput && bad.trace.center.empty());
    assert(!select_cross_result(bad, ordinary.observed, ordinary.start, ordinary.config,
                                320, 42, 123456).valid);
    auto bad_config = ordinary.config;
    bad_config.lookahead = std::numeric_limits<int>::min();
    assert(!select_cross_result(centered.cross, ordinary.observed, ordinary.start, bad_config,
                                320, 42, 123456).valid);
    assert(recover_cross_straight(binary, centered.start, centered.observed,
        {std::numeric_limits<float>::quiet_NaN(), 130}, centered.right_corner,
        centered.config, RingPhase::Normal).reason == CrossReason::NoCorners);
    auto malformed = centered.observed;
    malformed.right.pop_back();
    assert(recover_cross_straight(binary, centered.start, malformed,
        centered.left_corner, centered.right_corner, centered.config, RingPhase::Normal).reason == CrossReason::NoApproach);
    assert(cross_entry_corner({{100, 130}}, {{99, -100}}, {CornerType::Lower}) == cv::Point2f(-1, -1));
    assert(cross_entry_corner({{100, 130}}, {{0, -100}}, {CornerType::Unknown}) == cv::Point2f(-1, -1));
    assert(cross_entry_corner({{100, 130}}, {{0, -100}}, {}) == cv::Point2f(-1, -1));

    // 每次都用本帧数据，没有缓存上一帧READY或保留上一帧偏差。
    assert(centered.result().valid);
    no_exit.config.lookahead = 65;
    assert(!no_exit.result().valid);
    std::cout << "PASS: current-frame cross exit recovery, direction, no-exit and input guards\n";
}
