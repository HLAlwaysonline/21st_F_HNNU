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
        config.lookahead = 65; // 原有189→124的独立场景，不依赖正式默认行数。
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
        cross = tracker ? tracker->update(image, start, left, right, observed, lower_left, lower_right,
            config, phase, frame, 1000 + 30 * frame) :
            recover_cross_straight(image, start, left, right, lower_left, lower_right, config, phase);
        guidance = select_guidance_path(image, start, observed, cross,
            config, frame, 1000 + 30 * frame);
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
    // 184起扫入口：实际车头位于起扫行下方，已知遮挡不算白色证据。
    {
        auto body = binary.clone();
        body(cv::Rect(139, 194, 43, 46)).setTo(0);
        const auto saved = body.clone();
        DebugConfig cfg;
        const auto seed = find_start_line(body, cfg.bottom_skip, cfg.min_width);
        BorderTrace l, r; trace_borders(body, seed, l, r, 50);
        const auto lp = process_border(l), rp = process_border(r);
        const auto lc = find_corner_candidates(calculate_border_turns(lp), true);
        const auto rc = find_corner_candidates(calculate_border_turns(rp), false);
        const auto lt = classify_corners(lp, lc), rt = classify_corners(rp, rc);
        const auto cr = recover_cross_straight(body, seed, lp, rp,
            cross_entry_corner(lp, lc, lt), cross_entry_corner(rp, rc, rt), cfg, RingPhase::Normal, 50);
        assert(cr.reason == CrossReason::Ready);
        const auto selected = select_guidance_path(body, seed, {}, cr, {l,lp,lc,lt}, {r,rp,rc,rt},
            {}, {}, cfg, 20, 3000, 50);
        assert(selected.result.valid && selected.result.source == PathSource::CrossStraight &&
               selected.result.target_y == 130);
        assert(!selected.center.empty() && selected.center.back().y < 130);
        auto short_cross = cr;
        for (auto* points : {&short_cross.trace.left,&short_cross.trace.right,&short_cross.trace.center})
            while (!points->empty() && points->back().y < 139) points->pop_back();
        const auto short_selected = select_guidance_path(body, seed, {}, short_cross,
            {l,lp,lc,lt},{r,rp,rc,rt}, {},{},cfg,20,3000,50);
        assert(!short_selected.result.valid && !short_selected.center.empty() &&
               short_selected.result.target_y == 130); // 中线保留到139，不以139替代固定130。
        short_cross.reason = CrossReason::NoUpper;
        assert(!select_guidance_path(body,seed,{},short_cross,{l,lp,lc,lt},{r,rp,rc,rt},
            {},{},cfg,20,3000,50).result.valid); // 仅改状态为缺角，不能复用旧点列放行。
        assert(cv::norm(body, saved, cv::NORM_INF) == 0);
        body.row(160).setTo(0);
        const auto blocked = recover_cross_straight(body, seed, lp, rp,
            cr.corners.lower_left, cr.corners.lower_right, cfg, RingPhase::Normal, 50);
        assert(blocked.reason != CrossReason::Ready); // 车头上方黑带不能豁免。
    }
    // 显式旧窗口179→99：前瞻越过上角后，接出口实测边，不在上角处截断。
    auto window_image = binary.clone();
    window_image.row(60).copyTo(window_image.row(50));
    for (int y = 51; y < 60; ++y) window_image.row(50).copyTo(window_image.row(y));
    const StartLine window_start{true, 179, edge(179, true), edge(179, false)};
    BorderTrace window_l, window_r;
    trace_borders(window_image, window_start, window_l, window_r, 50);
    const auto wlp = process_border(window_l), wrp = process_border(window_r);
    const auto wlc = find_corner_candidates(calculate_border_turns(wlp), true);
    const auto wrc = find_corner_candidates(calculate_border_turns(wrp), false);
    DebugConfig window_config;
    window_config.bottom_skip = 60; window_config.lookahead = 80;
    const auto window_cross = recover_cross_straight(window_image, window_start, wlp, wrp,
        cross_entry_corner(wlp, wlc, classify_corners(wlp, wlc)),
        cross_entry_corner(wrp, wrc, classify_corners(wrp, wrc)), window_config, RingPhase::Normal, 50);
    const auto window_result = select_cross_result(window_cross, {}, window_start, window_config, 320, 1, 1);
    assert(window_cross.reason == CrossReason::Ready && window_result.valid);
    assert(window_result.target_y == 99 && window_result.source == PathSource::CrossStraight);
    assert(window_cross.trace.center.size() == 130 && window_cross.trace.center.back().y == 50);
    for (int outside : {0, 125, 255})
    {
        auto changed = window_image.clone();
        changed.rowRange(0, 50).setTo(outside);
        changed.rowRange(180, 240).setTo(outside);
        const auto recovered = recover_cross_straight(changed, window_start, wlp, wrp,
            window_cross.corners.lower_left, window_cross.corners.lower_right,
            window_config, RingPhase::Normal, 50);
        assert(recovered.reason == window_cross.reason &&
               recovered.trace.left == window_cross.trace.left &&
               recovered.trace.right == window_cross.trace.right &&
               recovered.trace.center == window_cross.trace.center);
    }
    assert(centered.cross.candidate && centered.cross.exit_y < centered.cross.entry_y);
    auto result = centered.result();
    assert(result.valid && result.source == PathSource::CrossStraight);
    assert(result.frame == 42 && result.timestamp_ms == 123456 && result.target_y == 124);
    assert(!result.left_visible && !result.right_visible && std::abs(result.deviation_x2) <= 2);
    for (const auto& p : centered.cross.trace.left)
        if (p.y < centered.lower_left.y && p.y >= centered.cross.corners.upper_left.y)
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
    // 下角越过ROI后不能偷看底部；车头也不得作为内侧路边。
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
            // 未经历史四角确认，不能从起扫行下方寻找缺失下角。
            assert(fixed.reason != CrossReason::Ready);
            const auto selected = select_cross_result(fixed, {}, start, centered.config, 320, 42, 123456);
            assert(!selected.valid);
            if (lower_y == 204 && !mirrored)
            {
                CrossTracker near_tracker;
                Pipeline primed(image, 0, RingPhase::Normal, &near_tracker, 1);
                auto right_missing = image.clone();
                right_missing(cv::Rect(238, 217, 82, 23)).setTo(255);
                Pipeline kept_near(right_missing, 0, RingPhase::Normal, &near_tracker, 2);
                assert(primed.cross.reason != CrossReason::Ready);
                assert(kept_near.cross.reason != CrossReason::Ready &&
                       kept_near.guidance.result.source != PathSource::CrossStraight);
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
    // 前瞻不能越过此场景的top_y=60，也不借上一帧READY填缺角。
    centered.config.lookahead = 180;
    assert(!centered.result().valid);
    no_upper.config.lookahead = 65;
    assert(!no_upper.result().valid);
    // 已经四角确认后，两下角离场，上角仍在：最终输出须从本帧出口边线续接。
    CrossTracker tracker;
    Pipeline confirmed(binary, 0, RingPhase::Normal, &tracker, 1);
    assert(confirmed.guidance.result.valid);
    assert(confirmed.cross.phase == CrossPhase::FourCorners);
    // 已确认四角、随后漏上角：前瞻仍在本帧下角之前，不能整段近端一并拦截。
    {
        CrossTracker approach_tracker;
        Pipeline primed(binary, 0, RingPhase::Normal, &approach_tracker, 1);
        auto near_config = primed.config; near_config.lookahead = 10; // y=179，入口约140。
        const auto waiting = approach_tracker.update(tee, no_upper.start, no_upper.left,
            no_upper.right, no_upper.observed, no_upper.lower_left, no_upper.lower_right,
            near_config, RingPhase::Normal, 2, 1060);
        const auto selected = select_guidance_path(tee, no_upper.start, no_upper.observed,
            waiting, near_config, 2, 1060);
        assert(waiting.phase == CrossPhase::FourCorners && waiting.reason == CrossReason::NoUpper);
        assert(selected.result.valid && selected.result.source == PathSource::ObservedPair);
        assert(waiting.entry_y < selected.result.target_y);
        // 同一帧把目标放到入口远端仍须等待，不能用近端结果穿越缺失出口。
        assert(!select_guidance_path(tee, no_upper.start, no_upper.observed,
            waiting, no_upper.config, 2, 1060).result.valid);
        // 一侧下角被分类为Unknown：只使用首拐点以前的双边，不把Unknown升级为下角。
        BorderTrace l, r; trace_borders(tee, no_upper.start, l, r, 60);
        const auto lp = process_border(l), rp = process_border(r);
        const auto lc = find_corner_candidates(calculate_border_turns(lp), true);
        const auto rc = find_corner_candidates(calculate_border_turns(rp), false);
        auto lt = classify_corners(lp, lc); const auto rt = classify_corners(rp, rc);
        assert(!lt.empty()); lt.front() = CornerType::Unknown;
        auto uncertain = waiting;
        uncertain.phase = CrossPhase::UpperContinuation; uncertain.entry_y = no_upper.start.y;
        near_config.lookahead = 29; // y=160，仍在首拐点之前。
        const auto choose = [&](const cv::Mat& image, const CrossStraightPath& cross,
                                const DebugConfig& cfg) {
            return select_guidance_path(image, no_upper.start, no_upper.observed, cross,
                {l,lp,lc,lt}, {r,rp,rc,rt}, {}, {}, cfg, 2, 1060, 60);
        };
        const auto approach = choose(tee, uncertain, near_config);
        assert(approach.result.valid && !approach.center.empty() &&
               approach.result.source == PathSource::ObservedPair);
        const auto far = choose(tee, uncertain, no_upper.config);
        assert(!far.result.valid && !far.center.empty());
        GuidancePredictor predictor;
        auto predicted = far;
        predictor.update(tee, no_upper.start, uncertain, no_upper.config, predicted, 60);
        assert(!predicted.result.valid && predicted.center == far.center);
        auto black = tee.clone(); black.row(170).setTo(0);
        assert(!choose(black, uncertain, near_config).result.valid);
        for (auto reason : {CrossReason::Blocked, CrossReason::Ambiguous, CrossReason::BadGeometry})
        {
            auto rejected = uncertain; rejected.reason = reason;
            assert(!choose(tee, rejected, near_config).result.valid);
        }
    }
    auto entered = binary.clone(); entered.rowRange(141, 240).setTo(255);
    Pipeline continuation(entered, 0, RingPhase::Normal, &tracker, 2);
    assert(continuation.guidance.result.valid &&
           continuation.guidance.result.source == PathSource::CrossStraight);
    assert(std::abs(continuation.guidance.result.deviation_x2) <= 2);
    assert(continuation.cross.phase == CrossPhase::UpperContinuation);
    // 连续新帧中短暂丢失出口，不得退回普通配对，也不得因500ms身份超时放弃续接。
    {
        CrossTracker held_tracker;
        Pipeline primed(binary, 0, RingPhase::Normal, &held_tracker, 1);
        const cv::Mat unseen(240, 320, CV_8UC1, cv::Scalar(255));
        for (std::uint64_t f = 2; f <= 22; ++f)
        {
            Pipeline waiting(unseen, 0, RingPhase::Normal, &held_tracker, f);
            assert(waiting.cross.candidate && !waiting.guidance.result.valid &&
                   waiting.cross.trace.center.empty());
            assert(waiting.cross.phase == CrossPhase::UpperContinuation);
        }
        Pipeline lost_start(cv::Mat(240, 320, CV_8UC1, cv::Scalar(0)),
                            0, RingPhase::Normal, &held_tracker, 23);
        assert(lost_start.cross.phase == CrossPhase::UpperContinuation &&
               !lost_start.guidance.result.valid && lost_start.cross.trace.center.empty());
        Pipeline recovered(entered, 0, RingPhase::Normal, &held_tracker, 24);
        assert(recovered.guidance.result.valid &&
               recovered.cross.reason == CrossReason::UpperExtension);
    }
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
    assert(no_history.cross.phase == CrossPhase::Normal);
    // 上角只在ROI内重新观测；不再用起扫行下方的像素延长十字身份。
    std::uint64_t moving_frame = 2;
    for (int upper_y : {135, 165})
    {
        auto advancing = scene(0, 0, false);
        advancing.rowRange(upper_y, 240).setTo(255);
        Pipeline moved(advancing, 0, RingPhase::Normal, &tracker, ++moving_frame);
        assert(moved.guidance.result.valid && moved.cross.reason == CrossReason::UpperExtension);
        assert(!moved.cross.trace.center.empty() && std::abs(moved.guidance.result.deviation_x2) <= 2);
    }
    Pipeline after_exit(scene(0, 0, false), 0, RingPhase::Normal, &tracker, ++moving_frame);
    assert(after_exit.guidance.result.valid && after_exit.guidance.result.source == PathSource::ObservedPair);
    assert(after_exit.cross.phase == CrossPhase::ExitRecovery);
    auto reappeared = scene(0, 0, false); reappeared.rowRange(165, 240).setTo(255);
    Pipeline interrupted(reappeared, 0, RingPhase::Normal, &tracker, ++moving_frame);
    assert(interrupted.cross.phase == CrossPhase::UpperContinuation && interrupted.guidance.result.valid);
    for (int i = 0; i < 3; ++i)
    {
        Pipeline recovered(scene(0, 0, false), 0, RingPhase::Normal, &tracker, ++moving_frame);
        assert(recovered.guidance.result.valid && recovered.guidance.result.source == PathSource::ObservedPair);
        assert(recovered.cross.phase == (i == 2 ? CrossPhase::Normal : CrossPhase::ExitRecovery));
    }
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
        if (fault < 2)
            assert(rejected.cross.phase == CrossPhase::UpperContinuation &&
                   rejected.cross.candidate && !rejected.guidance.result.valid);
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
