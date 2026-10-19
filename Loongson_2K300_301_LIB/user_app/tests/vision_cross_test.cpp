#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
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
        binary.row(y).colRange(std::max(1, edge(y, true, offset, heading)),
                              std::min(319, edge(y, false, offset, heading) + 1)).setTo(255);
    if (cross) binary.rowRange(105, 141).setTo(255);
    return binary;
}
struct Pipeline
{
    DebugConfig config;
    StartLine start;
    RoadTrace observed;
    CrossStraightPath cross;
    std::vector<cv::Point2f> left, right;
    cv::Point2f lower_left, lower_right;
    GuidancePath guidance;
    Pipeline(const cv::Mat& image, int offset = 0, RingPhase phase = RingPhase::Normal,
             CrossTracker* tracker = nullptr, std::uint64_t frame = 1)
    {
        start = {true, 189, edge(189, true, offset), edge(189, false, offset)};
        if (tracker)
        {
            start.left_x = 0; start.right_x = 319;
            while (start.left_x < 319 && image.at<unsigned char>(189, start.left_x) != 255) ++start.left_x;
            while (start.right_x > 0 && image.at<unsigned char>(189, start.right_x) != 255) --start.right_x;
        }
        BorderTrace l, r;
        trace_borders(image, start, l, r, 60);
        left = process_border(l); right = process_border(r);
        const auto lc = find_corner_candidates(calculate_border_turns(left), true);
        const auto rc = find_corner_candidates(calculate_border_turns(right), false);
        const auto ltypes = classify_corners(left, lc), rtypes = classify_corners(right, rc);
        lower_left = cross_entry_corner(left, lc, ltypes);
        lower_right = cross_entry_corner(right, rc, rtypes);
        observed = make_road_trace(l, r, left, right, start, 320, config);
        cross = tracker ? tracker->update(image, start, left, right, lower_left, lower_right,
            config, phase, frame, 1000 + 30 * frame) :
            recover_cross_straight(image, start, left, right, lower_left, lower_right, config, phase);
        RingStatus ring; ring.phase = phase; ring.observation_valid = true;
        guidance = select_guidance_path(image, start, observed, cross,
            {l, left, lc, ltypes}, {r, right, rc, rtypes}, ring, {}, 445, config,
            frame, 1000 + 30 * frame);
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
    std::cout << "four-corner pipeline: " << cross_reason_name(centered.cross.reason)
              << " lower=" << centered.lower_left << ',' << centered.lower_right
              << " upper=" << centered.cross.corners.upper_left << ',' << centered.cross.corners.upper_right << '\n';
    assert(centered.cross.reason == CrossReason::Ready);
    assert(centered.cross.candidate && centered.cross.exit_y < centered.cross.entry_y);
    auto result = centered.result();
    assert(result.valid && result.source == PathSource::CrossStraight);
    assert(result.frame == 42 && result.timestamp_ms == 123456 && result.target_y == 124);
    assert(!result.left_visible && !result.right_visible && std::abs(result.deviation_x2) <= 2);
    for (const auto& p : centered.cross.trace.left)
        if (p.y < centered.lower_left.y)
        {
            const auto& c = centered.cross.corners;
            const float x = c.lower_left.x + (c.lower_left.y - p.y) /
                (c.lower_left.y - c.upper_left.y) * (c.upper_left.x - c.lower_left.x);
            assert(std::abs(p.x - x) <= 0.51f);
        }
    for (std::size_t i = 0; i < centered.cross.trace.center.size(); ++i)
    {
        const auto& trace = centered.cross.trace;
        assert(trace.center[i].x == (trace.left[i].x + trace.right[i].x) / 2);
        if (i) assert(trace.center[i].y == trace.center[i - 1].y - 1);
    }
    // 左右斜着进入、不强制DEV=0，也不限制出口靠近入口外推线。
    for (float heading : {-0.45f, 0.0f, 0.45f})
        for (int offset : {-20, 20})
        {
            Pipeline angled(scene(offset, heading), offset);
            std::cout << "heading=" << heading << " offset=" << offset << ' '
                      << cross_reason_name(angled.cross.reason) << '\n';
            assert(angled.cross.reason == CrossReason::Ready && angled.result().valid);
        }
    Pipeline same_half(scene(20, 0.45f), 20);
    assert(same_half.cross.corners.upper_left.x > 160 && same_half.cross.corners.upper_right.x > 160);
    auto staggered = binary.clone();
    staggered(cv::Rect(160, 141, 160, 20)).setTo(255);
    Pipeline shifted(staggered);
    assert(std::abs(shifted.lower_left.y - shifted.lower_right.y) > 12);
    assert(shifted.cross.reason == CrossReason::Ready && shifted.result().valid);

    Pipeline ordinary(scene(0, 0, false));
    assert(ordinary.cross.reason == CrossReason::NoCorners && !ordinary.cross.candidate);
    assert(ordinary.result().valid && ordinary.result().source == PathSource::ObservedPair);
    for (auto phase : {RingPhase::Normal, RingPhase::Approach, RingPhase::EntryGap,
                      RingPhase::Fault, RingPhase::Exiting, RingPhase::Recovering})
    {
        Pipeline cross(binary, 0, phase);
        assert(cross.cross.reason == CrossReason::Ready && cross.result().valid);
    }
    for (auto phase : {RingPhase::Entering, RingPhase::Inside})
    {
        Pipeline ring(binary, 0, phase);
        assert(ring.cross.reason == CrossReason::RingActive && !ring.cross.candidate);
        assert(ring.cross.trace.center.empty() && ring.result().source != PathSource::CrossStraight);
    }
    Pipeline unknown(binary, 0, static_cast<RingPhase>(99));
    assert(unknown.cross.reason == CrossReason::BadInput && !unknown.result().valid);
    assert(std::string(cross_reason_name(CrossReason::RingActive)) == "RING_ACTIVE");

    auto tee = binary.clone(); tee.rowRange(0, 105).setTo(0);
    Pipeline no_upper(tee, 0, RingPhase::Fault);
    assert(no_upper.cross.reason == CrossReason::NoUpper && no_upper.cross.candidate);
    assert(!no_upper.result().valid);
    auto missing_left = binary.clone();
    missing_left(cv::Rect(0, 60, 160, 45)).setTo(255);
    Pipeline one_upper_missing(missing_left);
    assert(one_upper_missing.cross.reason == CrossReason::NoUpper && !one_upper_missing.result().valid);
    auto fork = tee.clone();
    fork(cv::Rect(85, 60, 55, 45)).setTo(255);
    fork(cv::Rect(180, 60, 55, 45)).setTo(255);
    Pipeline multiple_exits(fork);
    assert(multiple_exits.cross.reason == CrossReason::Ambiguous && !multiple_exits.result().valid);
    no_upper.config.lookahead = 10;
    assert(no_upper.result().valid && no_upper.result().source == PathSource::ObservedPair);
    auto obstacle = binary.clone(); obstacle(cv::Rect(150, 120, 20, 5)).setTo(0);
    auto bridge = bridge_cross_corners(obstacle, centered.start, centered.left, centered.right,
                                       centered.cross.corners, centered.config);
    assert(bridge.reason == CrossReason::Blocked && bridge.trace.center.empty());
    obstacle(cv::Rect(150, 120, 20, 5)).setTo(kRoadInvalid);
    assert(bridge_cross_corners(obstacle, centered.start, centered.left, centered.right,
        centered.cross.corners, centered.config).reason == CrossReason::Blocked);

    auto c = centered.cross.corners;
    std::swap(c.upper_left, c.upper_right);
    const auto wrong_pair = bridge_cross_corners(binary, centered.start, centered.left, centered.right,
                                                c, centered.config);
    assert(wrong_pair.reason == CrossReason::BadGeometry);
    assert(!select_cross_result(wrong_pair, ordinary.observed, ordinary.start,
        ordinary.config, 320, 42, 123456).valid);
    c = centered.cross.corners; c.upper_left.y = c.lower_left.y;
    assert(bridge_cross_corners(binary, centered.start, centered.left, centered.right,
                                c, centered.config).reason == CrossReason::BadGeometry);
    c = centered.cross.corners; c.upper_right.x = std::numeric_limits<float>::quiet_NaN();
    assert(bridge_cross_corners(binary, centered.start, centered.left, centered.right,
                                c, centered.config).reason == CrossReason::BadGeometry);
    c = centered.cross.corners; c.upper_left.x = -1;
    assert(bridge_cross_corners(binary, centered.start, centered.left, centered.right,
                                c, centered.config).reason == CrossReason::BadGeometry);
    c = centered.cross.corners;
    c.lower_left.y = c.lower_right.y = 230;
    c.upper_left.y = c.upper_right.y = 200;
    assert(bridge_cross_corners(binary, centered.start, {}, {}, c,
                                centered.config).reason == CrossReason::BadGeometry);
    auto malformed = centered.left; malformed.clear();
    assert(bridge_cross_corners(binary, centered.start, malformed, centered.right,
        centered.cross.corners, centered.config).reason == CrossReason::NoApproach);
    assert(bridge_cross_corners(cv::Mat(), centered.start, centered.left, centered.right,
        centered.cross.corners, centered.config).reason == CrossReason::BadInput);
    auto bad_config = centered.config; bad_config.lookahead = std::numeric_limits<int>::min();
    assert(bridge_cross_corners(binary, centered.start, centered.left, centered.right,
        centered.cross.corners, bad_config).reason == CrossReason::BadInput);
    assert(cross_entry_corner({{100, 130}}, {{99, -100}}, {CornerType::Lower}) == cv::Point2f(-1, -1));
    assert(cross_entry_corner({{100, 130}}, {{0, -100}}, {CornerType::Unknown}) == cv::Point2f(-1, -1));
    // 接近十字后，下角仍在完整视野内，但已贴近/越过189行；车头不得作为内侧路边。
    for (int lower_y : {184, 204})
    {
        cv::Mat close(240, 320, CV_8UC1, cv::Scalar(0));
        for (int y = 60; y < 240; ++y)
        {
            const int l = y < 103 ? static_cast<int>(123 + 0.35f * (y - 103)) :
                y < lower_y ? 0 : static_cast<int>(std::lround(62 - 0.6f * (y - lower_y)));
            const int r = y < 92 ? static_cast<int>(193 + 0.35f * (y - 92)) :
                y < 217 ? 319 : 238;
            close.row(y).colRange(l, r + 1).setTo(255);
        }
        close(cv::Rect(140, 194, 40, 46)).setTo(0); // 仅189行以下的车头遮挡
        for (bool mirrored : {false, true})
        {
            cv::Mat image = close.clone();
            if (mirrored) cv::flip(close, image, 1);
            const int l = lower_y == 184 ? 59 : 0;
            const StartLine start{true, 189, mirrored ? 0 : l, mirrored ? 319 - l : 319};
            const auto recover = [&](const cv::Mat& input)
            {
                BorderTrace left_raw, right_raw;
                trace_borders(input, start, left_raw, right_raw, 60);
                const auto left = process_border(left_raw), right = process_border(right_raw);
                const auto lc = find_corner_candidates(calculate_border_turns(left), true);
                const auto rc = find_corner_candidates(calculate_border_turns(right), false);
                return recover_cross_straight(input, start, left, right,
                    cross_entry_corner(left, lc, classify_corners(left, lc)),
                    cross_entry_corner(right, rc, classify_corners(right, rc)),
                    centered.config, RingPhase::Normal);
            };
            const auto fixed = recover(image);
            assert(fixed.reason == CrossReason::Ready);
            const auto selected = select_cross_result(fixed, {}, start, centered.config, 320, 42, 123456);
            assert(selected.valid && selected.source == PathSource::CrossStraight);
            assert(fixed.corners.lower_left.x < fixed.corners.lower_right.x);
            // 必须是外侧真实下角，不是车头140/180附近的角。
            assert(fixed.corners.lower_left.x < 110 && fixed.corners.lower_right.x > 209);
            if (lower_y == 204 && !mirrored)
            {
                CrossTracker near_tracker;
                Pipeline primed(image, 0, RingPhase::Normal, &near_tracker, 1);
                auto right_missing = image.clone();
                right_missing(cv::Rect(238, 217, 82, 23)).setTo(255);
                Pipeline kept_near(right_missing, 0, RingPhase::Normal, &near_tracker, 2);
                assert(kept_near.guidance.result.valid);
                assert(kept_near.cross.corners.lower_left.y > 189);
                const auto& target = kept_near.cross.trace.left[189 - 124];
                assert(target.x >= 105 && target.x <= 116);
            }
            auto missing = image.clone();
            missing.rowRange(60, 110).setTo(0);
            assert(recover(missing).reason != CrossReason::Ready);
            auto blocked = image.clone();
            blocked(cv::Rect(140, 120, 40, 10)).setTo(0);
            const auto rejected = recover(blocked);
            assert(!select_cross_result(rejected, {}, start, centered.config, 320, 42, 123456).valid);
            auto unseen = image.clone();
            unseen.rowRange(190, 240).setTo(kRoadInvalid);
            assert(recover(unseen).reason != CrossReason::Ready);
            assert(recover(cv::Mat(240, 320, CV_8UC1, cv::Scalar(255))).reason != CrossReason::Ready);
            for (auto phase : {RingPhase::Entering, RingPhase::Inside})
                assert(recover_cross_straight(image, start, {}, {}, {-1, -1}, {-1, -1},
                    centered.config, phase).reason == CrossReason::RingActive);
        }
    }
    // 不把有限补线延伸到上角之外，也不借上一帧READY填缺角。
    centered.config.lookahead = 180;
    assert(!centered.result().valid);
    no_upper.config.lookahead = 65;
    assert(!no_upper.result().valid);
    // 已经四角确认后，两下角离场，上角仍在：最终输出须从本帧出口边线续接。
    CrossTracker tracker;
    Pipeline confirmed(binary, 0, RingPhase::Normal, &tracker, 1);
    assert(confirmed.guidance.result.valid);
    auto entered = binary.clone(); entered.rowRange(141, 240).setTo(255);
    Pipeline continuation(entered, 0, RingPhase::Normal, &tracker, 2);
    assert(continuation.guidance.result.valid &&
           continuation.guidance.result.source == PathSource::CrossStraight);
    assert(std::abs(continuation.guidance.result.deviation_x2) <= 2);
    for (bool lost_left : {false, true})
    {
        CrossTracker partial_tracker;
        Pipeline primed(binary, 0, RingPhase::Normal, &partial_tracker, 1);
        auto partial = binary.clone();
        partial(cv::Rect(lost_left ? 0 : 160, 141, 160, 99)).setTo(255);
        Pipeline one_missing(partial, 0, RingPhase::Normal, &partial_tracker, 2);
        assert(one_missing.guidance.result.valid &&
               one_missing.guidance.result.source == PathSource::CrossStraight);
        // 没丢下角的一侧仍与原四角补线相同，不被出口拟合替换。
        const auto& retained = lost_left ? one_missing.cross.trace.right : one_missing.cross.trace.left;
        const auto& original = lost_left ? primed.cross.trace.right : primed.cross.trace.left;
        assert(std::equal(original.begin(), original.end(), retained.begin()));
    }
    CrossTracker unconfirmed;
    Pipeline no_history(entered, 0, RingPhase::Normal, &unconfirmed, 1);
    assert(no_history.guidance.result.source != PathSource::CrossStraight);
    // 上角进入190~239行仍是可观测上角；不把旧起点189误当成离场。
    std::uint64_t moving_frame = 2;
    for (int upper_y : {135, 165, 195, 225})
    {
        auto advancing = scene(0, 0, false);
        advancing.rowRange(upper_y, 240).setTo(255);
        Pipeline moved(advancing, 0, RingPhase::Normal, &tracker, ++moving_frame);
        assert(moved.guidance.result.valid && moved.cross.reason == CrossReason::UpperExtension);
        assert(!moved.cross.trace.center.empty() && std::abs(moved.guidance.result.deviation_x2) <= 2);
    }
    Pipeline after_exit(scene(0, 0, false), 0, RingPhase::Normal, &tracker, ++moving_frame);
    assert(after_exit.guidance.result.valid && after_exit.guidance.result.source == PathSource::ObservedPair);
    // 当前帧重新估计方向：斜入的出口不能用历史DEV或图像中轴代替。
    CrossTracker angled_tracker;
    const auto angled_image = scene(20, 0.3f);
    Pipeline angled_confirmed(angled_image, 20, RingPhase::Normal, &angled_tracker, 1);
    auto angled_entered = angled_image.clone(); angled_entered.rowRange(141, 240).setTo(255);
    Pipeline angled_exit(angled_entered, 20, RingPhase::Normal, &angled_tracker, 2);
    assert(angled_exit.guidance.result.valid &&
        std::abs(angled_exit.guidance.result.deviation_x2 / 2.0 - 39.5) < 3);
    // 一角缺失/遮挡、通道变黑、断帧或入环都不能输出上一帧延伸线。
    for (int fault : {0, 1, 2, 3})
    {
        CrossTracker guarded;
        Pipeline primed(binary, 0, RingPhase::Normal, &guarded, 1);
        auto damaged = entered.clone();
        if (fault == 0) damaged(cv::Rect(0, 60, 160, 45)).setTo(255);
        if (fault == 1) damaged(cv::Rect(150, 120, 20, 5)).setTo(0);
        Pipeline rejected(damaged, 0, fault == 3 ? RingPhase::Inside : RingPhase::Normal,
                          &guarded, fault == 2 ? 30 : 2);
        assert(rejected.guidance.result.source != PathSource::CrossStraight);
    }
    CrossTracker fork_tracker;
    Pipeline fork_confirmed(binary, 0, RingPhase::Normal, &fork_tracker, 1);
    auto fork_exit = entered.clone();
    fork_exit.rowRange(60, 105).setTo(0);
    fork_exit(cv::Rect(100, 60, 49, 45)).setTo(255);
    fork_exit(cv::Rect(168, 60, 49, 45)).setTo(255);
    Pipeline ambiguous_exit(fork_exit, 0, RingPhase::Normal, &fork_tracker, 2);
    // 无足够连通支撑或存在多出口歧义都应拒绝；只验最终行为，不绑定内部拒绝名称。
    assert(!ambiguous_exit.guidance.result.valid &&
           ambiguous_exit.guidance.result.source != PathSource::CrossStraight);
    std::cout << "PASS: same-side four-corner bridge, reverse search, geometry and missing-corner guards\n";
}
