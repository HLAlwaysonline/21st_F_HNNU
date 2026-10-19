#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace
{
using namespace vision;
struct Border
{
    BorderTrace raw;
    std::vector<cv::Point2f> path;
    std::vector<BorderTurn> corners;
    std::vector<CornerType> types;
    explicit Border(int x = -1)
    {
        if (x < 0) return;
        for (int y = 189; y >= 60; --y) raw.points.emplace_back(x, y);
        raw.stop_reason = BorderStopReason::ReachedLimit;
        path = process_border(raw);
    }
    GuidanceBorder view() const { return {raw, path, corners, types}; }
};
struct Scene
{
    cv::Mat binary{240, 320, CV_8UC1, cv::Scalar(0)};
    cv::Mat H = (cv::Mat_<double>(3, 3) << 4.45, 0, -500, 0, 4.45, 800, 0, 0, 1);
    StartLine start{true, 189, 80, 180};
    DebugConfig config;
    Border left{80}, right{180};
    RoadTrace observed;
    CrossStraightPath cross;
    RingStatus ring;
    Scene() { binary.colRange(80, 181).setTo(255); ring.observation_valid = true; }
    GuidancePath select() const
    {
        return select_guidance_path(binary, start, observed, cross, left.view(), right.view(),
                                    ring, H, 445, config, 42, 123456);
    }
    void pair()
    {
        for (int y = 189; y >= 60; --y)
        {
            observed.left.emplace_back(80, y);
            observed.right.emplace_back(180, y);
            observed.center.emplace_back(130, y);
        }
    }
};
void normal(const GuidancePath& p, PathSource source)
{
    assert(p.result.valid && p.result.target_found && p.result.source == source);
    assert(p.result.frame == 42 && p.result.timestamp_ms == 123456 && p.result.target_y == 124);
    assert(std::abs(p.result.center_x2 - 260) <= 1);
    assert(std::abs(p.result.deviation_x2 + 60) <= 1); // 原图130-160，不是地面X
    assert(!p.result.left_visible && !p.result.right_visible && p.result.road_width == 0);
    assert(p.center.size() >= 9 && p.result.valid_rows == static_cast<int>(p.center.size()));
    for (std::size_t i = 1; i < p.center.size(); ++i)
        assert(p.center[i].y == p.center[i - 1].y - 1);
}
}

int main()
{
    using namespace vision;
    // 左右边界/补线与选中中线均为1像素；无效帧保留本帧边界，不画中线。
    const std::vector<cv::Point2f> shown_left{{2, 30}, {2, 10}};
    const std::vector<cv::Point2f> shown_right{{38, 30}, {38, 10}};
    RoadTrace shown_pair;
    shown_pair.center = {{10, 30}, {10, 10}};
    CrossStraightPath shown_cross;
    shown_cross.trace.left = {{15, 30}, {15, 10}};
    shown_cross.trace.right = {{25, 30}, {25, 10}};
    shown_cross.trace.center = {{20, 30}, {20, 10}};
    GuidancePath shown;
    shown.center = {{30, 30}, {30, 10}};
    shown.result.target_y = 20;
    for (auto source : {PathSource::ObservedPair, PathSource::CrossStraight,
                        PathSource::LeftNormal, PathSource::RightNormal, PathSource::None})
        for (bool valid : {false, true})
        {
            shown.result.source = source;
            shown.result.valid = valid;
            cv::Mat image(40, 40, CV_8UC3, cv::Scalar(0)), expected = image.clone();
            const bool bridge = valid && source == PathSource::CrossStraight;
            const int lx = bridge ? 15 : 2, rx = bridge ? 25 : 38;
            cv::line(expected, {lx, 30}, {lx, 20}, cv::Scalar(255, 0, 255), 1);
            cv::line(expected, {rx, 30}, {rx, 20}, cv::Scalar(255, 255, 0), 1);
            if (valid && source != PathSource::None)
            {
                const int x = source == PathSource::ObservedPair ? 10 :
                    source == PathSource::CrossStraight ? 20 : 30;
                cv::line(expected, {x, 30}, {x, 20}, cv::Scalar(0, 255, 0), 1);
            }
            draw_guidance_path(image, shown_left, shown_right, shown_pair, shown_cross, shown);
            assert(cv::norm(image, expected, cv::NORM_INF) == 0);
        }
    // 斜线跨过前瞻行时准确裁到该行；不接回随后绕回近处的尾段，不修改原点列。
    const std::vector<cv::Point2f> loop{{2, 30}, {12, 10}, {32, 30}};
    shown.result.valid = false;
    cv::Mat clipped(40, 40, CV_8UC3, cv::Scalar(0)), expected = clipped.clone();
    draw_guidance_path(clipped, loop, {}, shown_pair, shown_cross, shown);
    cv::line(expected, {2, 30}, {7, 20}, cv::Scalar(255, 0, 255), 1);
    assert(cv::norm(clipped, expected, cv::NORM_INF) == 0 && loop.size() == 3);
    for (int target_y : {-1, 40, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
    {
        shown.result.target_y = target_y;
        clipped.setTo(0);
        draw_guidance_path(clipped, loop, {}, shown_pair, shown_cross, shown);
        assert(cv::norm(clipped, cv::NORM_INF) == 0);
    }
    Scene s;
    // 原来必须双边同行；现在可靠左/右边分别可以生成带来源的中线。
    s.right = Border{}; normal(s.select(), PathSource::LeftNormal);
    s.left = Border{}; s.right = Border{180}; normal(s.select(), PathSource::RightNormal);
    s.left = Border{80}; normal(s.select(), PathSource::LeftNormal);
    s.pair();
    auto p = s.select();
    assert(p.result.valid && p.result.source == PathSource::ObservedPair && p.center.empty());
    const auto old = select_cross_result(s.cross, s.observed, s.start, s.config, 320, 42, 123456);
    assert(p.result.center_x2 == old.center_x2 && p.result.road_width == old.road_width);

    // 左右镜像阶段选侧；就算原双边路径有效，也按阶段选定边界，不暗换另一侧。
    for (auto side : {RingSide::Left, RingSide::Right})
        for (auto phase : {RingPhase::Entering, RingPhase::Inside,
                           RingPhase::Exiting, RingPhase::Recovering})
        {
            s.ring = {phase, side, true};
            const bool same = phase == RingPhase::Entering || phase == RingPhase::Exiting;
            const bool choose_left = (side == RingSide::Left) == same;
            normal(s.select(), choose_left ? PathSource::LeftNormal : PathSource::RightNormal);
            Border saved = choose_left ? s.left : s.right;
            (choose_left ? s.left : s.right) = Border{};
            p = s.select();
            assert(!p.result.valid && p.result.source == PathSource::None);
            assert(std::string(p.reason) == "RING_WAIT");
            (choose_left ? s.left : s.right) = saved;
        }
    s.ring = {RingPhase::Entering, RingSide::None, true}; assert(!s.select().result.valid);
    s.ring = {RingPhase::Inside, RingSide::Left, false}; assert(!s.select().result.valid);
    s.ring = {static_cast<RingPhase>(99), RingSide::Left, true}; assert(!s.select().result.valid);
    s.ring = {RingPhase::Normal, RingSide::None, true};

    // 四角已确认的十字优先；缺上角/出口歧义不能靠单边候选绕过。
    s.cross.reason = CrossReason::Ready; s.cross.candidate = true; s.cross.entry_y = 140;
    s.cross.trace = s.observed;
    assert(s.select().result.source == PathSource::CrossStraight);
    for (auto reason : {CrossReason::NoUpper, CrossReason::Blocked, CrossReason::Ambiguous,
                        CrossReason::BadGeometry, CrossReason::BadInput})
    {
        s.cross.reason = reason;
        p = s.select(); assert(!p.result.valid && p.center.empty());
        assert(std::string(p.reason) == "CROSS_WAIT");
    }
    s.cross.reason = CrossReason::NoUpper; s.config.lookahead = 10;
    assert(s.select().result.source == PathSource::ObservedPair); // 尚在入口近侧
    s.config.lookahead = 65; s.cross = {}; s.observed = {};
    s.ring = {RingPhase::Fault, RingSide::Left, true}; assert(!s.select().result.valid);
    s.ring = {RingPhase::Normal, RingSide::None, true};

    // 候选超时撤销后，仍须靠本帧几何检查恢复；不借此取消真正入环后的FAULT。
    RingTracker tracker;
    std::uint64_t frame = 0, now = 1000;
    const auto feed = [&](const RingObservation& observation, int count)
    {
        for (int i = 0; i < count; ++i)
            s.ring = tracker.update(observation, ++frame, now += 50);
    };
    RingObservation observation;
    observation.start_valid = true;
    observation.left.samples = observation.right.samples = 80;
    feed(observation, 25);
    observation.right.corners = 1; observation.right.first_corner = CornerType::Lower;
    observation.right.invalid_samples = 8; observation.right.turn_sum_deg = 110;
    feed(observation, 3); assert(s.ring.phase == RingPhase::Approach);
    observation.right = {}; // 没有I证据，不能作为已知内侧缺口维持候选
    s.observed = {}; s.right = Border{};
    feed(observation, 12);
    assert(s.ring.phase == RingPhase::Normal && !s.ring.observation_valid);
    normal(s.select(), PathSource::LeftNormal);
    s.binary.row(150).setTo(0); assert(!s.select().result.valid);
    s.binary.colRange(80, 181).setTo(255);
    s.ring = {RingPhase::Fault, RingSide::Right, false};
    assert(!s.select().result.valid); // 真正FAULT的选线拒绝没有删掉
    s.ring = {RingPhase::Normal, RingSide::None, true};

    // 未入环候选等待/改判不等于路线已确认，不能绕过十字缺角与白路检查。
    for (const auto phase : {RingPhase::EntryGap, RingPhase::Approach})
        for (const auto side : {RingSide::Left, RingSide::Right})
        {
            s.ring = {phase, side, true};
            s.cross.candidate = true; s.cross.entry_y = 140;
            s.cross.reason = CrossReason::NoUpper;
            p = s.select();
            assert(!p.result.valid && std::string(p.reason) == "CROSS_WAIT");
            s.cross = {};
            normal(s.select(), PathSource::LeftNormal);
            s.binary.row(150).setTo(0);
            assert(!s.select().result.valid);
            s.binary.colRange(80, 181).setTo(255);
        }
    s.ring = {RingPhase::Normal, RingSide::None, true};

    // 可信段不包含首次I及尾段，原始轮廓和元数据不改。
    Border b{80}; b.raw.invalid_samples = 1; b.raw.invalid_side_indices = {70};
    auto segment = guidance_border_segment(b.view());
    assert(segment.points.size() == 70 && segment.invalid_side_indices.empty());
    assert(b.raw.points.size() == 130 && b.raw.invalid_samples == 1);
    b.corners = {{15, -110}}; b.types = {CornerType::Lower};
    segment = guidance_border_segment(b.view());
    assert(segment.points.size() < 70 && segment.points.back().y > 124);
    assert(guidance_border_segment(b.view(), true).points.size() == 70);
    b.types[0] = CornerType::Unknown;
    assert(guidance_border_segment(b.view()).points.size() == segment.points.size());
    b.types[0] = CornerType::Upper;
    assert(guidance_border_segment(b.view()).points.front().y < 189);
    b.types.clear(); assert(guidance_border_segment(b.view()).points.empty());
    b.types = {CornerType::Invalid}; assert(guidance_border_segment(b.view(), true).points.empty());
    b.types = {CornerType::Lower}; b.corners[0].point_index = 999;
    assert(guidance_border_segment(b.view()).points.empty());
    b.corners[0].point_index = 15; b.path[15].x = std::numeric_limits<float>::quiet_NaN();
    assert(guidance_border_segment(b.view()).points.empty());

    // 不允许越过黑块、无效行、太短的观测或明显分歧的双候选。
    s.binary.row(150).setTo(0); assert(!s.select().result.valid);
    s.binary.row(150).setTo(kRoadInvalid); assert(!s.select().result.valid);
    s.binary.setTo(0); assert(!s.select().result.valid); // 不继承上一帧金线
    s = Scene{}; s.right = Border{};
    s.left.raw.invalid_samples = 1; s.left.raw.invalid_side_indices = {50};
    assert(!s.select().result.valid); // 首次I在目标之前
    s = Scene{}; s.right = Border{};
    s.left.corners = {{15, -110}}; s.left.types = {CornerType::Upper};
    assert(!s.select().result.valid); // 远处孤立上角段不能代替近端到前瞻的连续中线
    s = Scene{}; s.right = Border{230}; s.binary.colRange(80, 231).setTo(255);
    p = s.select(); assert(!p.result.valid && std::string(p.reason) == "NORMAL_DISAGREE");
    s = Scene{}; s.H *= -7; normal(s.select(), PathSource::LeftNormal);
    s.H.setTo(0); assert(!s.select().result.valid);
    s.H = cv::Mat::eye(2, 2, CV_64F); assert(!s.select().result.valid);
    s = Scene{}; s.H.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
    assert(!s.select().result.valid);
    s = Scene{}; s.start.valid = false; assert(!s.select().result.valid);
    s = Scene{}; s.config.lookahead = 200; assert(!s.select().result.valid);
    s.config.lookahead = std::numeric_limits<int>::max(); assert(!s.select().result.valid);
    s = Scene{}; s.start.y = std::numeric_limits<int>::min(); assert(!s.select().result.valid);
    std::cout << "PASS: trusted-border guidance, mirrored selection and cross authority\n";
}
