#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>
#include <limits>
#include <string>

int main()
{
    using namespace vision;
    assert(DebugConfig{}.bottom_skip == 55 && DebugConfig{}.lookahead == 54);
    // F428轮廓最小化：右边贴画框后回到真实边界，与左侧在封口相遇。
    {
        cv::Mat image(240,320,CV_8UC1,cv::Scalar(0));
        const std::vector<cv::Point> polygon{{97,184},{133,146},{153,130},{166,122},
            {196,110},{219,106},{234,106},{235,106},{250,106},{277,110},{319,122},{319,184}};
        cv::fillPoly(image,std::vector<std::vector<cv::Point>>{polygon},cv::Scalar(255));
        const auto H = make_ground_homography({{134.49f,125.89f},{177.63f,124.57f},
            {184.23f,148.47f},{129.40f,151.15f}},200,125);
        const auto run = [&](const cv::Mat& binary, const cv::Mat& transform,
                             bool missing_meeting = false, bool interior_invalid = false,
                             bool cross_wait = false) {
            DebugConfig cfg;
            const auto seed = find_start_line(binary,cfg.bottom_skip,cfg.min_width);
            BorderTrace l,r; trace_borders(binary,seed,l,r,50);
            if (missing_meeting) r.stop_reason = BorderStopReason::StepLimit;
            if (interior_invalid) ++r.invalid_samples; // 真正I不可与画外采样一并豁免。
            const auto lp=process_border(l),rp=process_border(r);
            const auto lc=find_corner_candidates(calculate_border_turns(lp),true);
            const auto rc=find_corner_candidates(calculate_border_turns(rp),false);
            const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
            const auto observed=make_road_trace(l,r,lp,rp,seed,320,cfg,50);
            CrossStraightPath cross;
            if (cross_wait) { cross.candidate=true; cross.entry_y=150; cross.reason=CrossReason::NoUpper; }
            const cv::Mat inverse=transform.inv();
            return select_guidance_path(binary,seed,observed,cross,
                {l,lp,lc,lt},{r,rp,rc,rt},transform,inverse,cfg,429,10000,50);
        };
        const auto saved=image.clone();
        const auto connected=run(image,H);
        assert(connected.result.valid && connected.result.target_y==130);
        assert(connected.result.source==PathSource::EdgeMeeting && connected.center.back().y==106);
        assert(!connected.result.left_visible && !connected.result.right_visible && connected.result.road_width==0);
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        assert(!run(image,H,true).result.valid);
        assert(!run(image,H,false,true).result.valid);
        assert(!run(image,H,false,false,true).result.valid);
        for (int bad : {kRoadBlack,kRoadInvalid})
        {
            auto blocked=image.clone(); blocked(cv::Rect(230,128,50,5)).setTo(bad);
            assert(!run(blocked,H).result.valid); // 连接线必须拒绝岛心/无效像素。
        }
        cv::Mat mirrored; cv::flip(image,mirrored,1);
        const cv::Mat reflect=(cv::Mat_<double>(3,3)<<-1,0,319,0,1,0,0,0,1);
        const cv::Mat world_reflect=(cv::Mat_<double>(3,3)<<-1,0,0,0,1,0,0,0,1);
        const auto mirror_result=run(mirrored,world_reflect*H*reflect);
        assert(mirror_result.result.valid && mirror_result.result.source==PathSource::EdgeMeeting);
        assert(std::abs(connected.result.center_x2+mirror_result.result.center_x2-638)<=2);
        const auto seed=find_start_line(image,55,12);
        BorderTrace l,r; trace_borders(image,seed,l,r,50);
        assert(r.frame_edge_samples>0 && r.invalid_samples==r.frame_edge_samples);
        assert(observed_border_size(r)==0); // 画框不得冒充实测边界。
        cv::Mat overlay; cv::cvtColor(image,overlay,cv::COLOR_GRAY2BGR);
        draw_guidance_path(overlay,l,r,{}, {},connected);
        assert(overlay.at<cv::Vec3b>(148,319)==cv::Vec3b(0,165,255)); // 画框辅助段单独标记。
        const cv::Point endpoint(static_cast<int>(std::lround(connected.center.back().x)),106);
        assert(overlay.at<cv::Vec3b>(endpoint)==cv::Vec3b(0,255,0));
    }
    // 正式整链：184起扫→八邻域→拐点/十字→完整中线→固定130采样。
    {
        cv::Mat camera(240, 320, CV_8UC1, cv::Scalar(0));
        camera.colRange(80, 241).setTo(255);
        camera(cv::Rect(139, 194, 43, 46)).setTo(0);
        DebugConfig cfg;
        const auto run = [&](const cv::Mat& image) {
            const auto seed = find_start_line(image, cfg.bottom_skip, cfg.min_width);
            BorderTrace l, r; trace_borders(image, seed, l, r, 50);
            const auto lp = process_border(l), rp = process_border(r);
            const auto lc = find_corner_candidates(calculate_border_turns(lp), true);
            const auto rc = find_corner_candidates(calculate_border_turns(rp), false);
            const auto lt = classify_corners(lp, lc), rt = classify_corners(rp, rc);
            const auto pair = make_road_trace(l, r, lp, rp, seed, 320, cfg, 50);
            CrossTracker tracker;
            const auto cr = tracker.update(image, seed, lp, rp, pair,
                cross_entry_corner(lp, lc, lt), cross_entry_corner(rp, rc, rt),
                cfg, RingPhase::Normal, 12, 3456, 50);
            return select_guidance_path(image, seed, pair, cr, {l,lp,lc,lt}, {r,rp,rc,rt},
                {}, {}, cfg, 12, 3456, 50);
        };
        const auto unchanged = camera.clone();
        const auto clear = run(camera);
        assert(clear.result.valid && clear.result.target_y == 130);
        assert(clear.result.frame == 12 && clear.result.timestamp_ms == 3456);
        assert(!clear.center.empty() && clear.center.front().y == 179);
        assert(clear.center.back().y == 50); // 不能在前瞻130行截断。
        cfg.lookahead = 10;
        const auto independent = run(camera);
        assert(independent.center == clear.center && independent.result.target_y == 174);
        cfg.lookahead = 54;
        assert(cv::norm(camera, unchanged, cv::NORM_INF) == 0);
        auto blocked = camera.clone(); blocked.row(170).setTo(0);
        assert(!run(blocked).result.valid); // 遮挡上方的黑区不能被跳过。
        blocked = camera.clone(); blocked.row(110).setTo(0);
        const auto stopped = run(blocked);
        assert(stopped.result.valid && stopped.result.target_y == 130);
        for (const auto p : stopped.center) assert(p.y > 110); // 在黑区近侧结束，不接远端。
        blocked = camera.clone(); blocked.rowRange(0, 139).setTo(0);
        const auto at_limit = run(blocked);
        assert(!at_limit.result.valid && at_limit.result.target_y == 130);
        assert(!at_limit.center.empty() && at_limit.center.back().y == 139);
        cv::Mat prefix_overlay; cv::cvtColor(blocked, prefix_overlay, cv::COLOR_GRAY2BGR);
        draw_guidance_path(prefix_overlay, {}, {}, {}, {}, at_limit);
        assert(prefix_overlay.at<cv::Vec3b>(145,160) == cv::Vec3b(0,255,0));
        blocked.row(139).setTo(0);
        assert(!run(blocked).result.valid); // 不能输出140行及更近的目标。
        // 单边也走正式入口：忽略车头近端、维持白区连续性、不能把遮挡算作支持。
        const StartLine seed{true,239,80,240};
        cfg.bottom_skip = 0; cfg.lookahead = 109; // 显式指定239起点到130目标。
        BorderTrace left, absent;
        left.stop_reason = BorderStopReason::ReachedLimit;
        for (int y=239; y>=50; --y) left.points.emplace_back(80,y);
        const auto path = process_border(left);
        const std::vector<BorderTurn> no_corners;
        const std::vector<CornerType> no_types;
        const std::vector<cv::Point2f> no_path;
        const cv::Mat H = (cv::Mat_<double>(3,3) << 445.0/160,0,0,0,445.0/160,0,0,0,1);
        const cv::Mat inverse = H.inv();
        const auto single = select_guidance_path(camera,seed,{}, {},
            {left,path,no_corners,no_types}, {absent,no_path,no_corners,no_types},
            H,inverse,cfg,12,3456,50);
        assert(single.result.valid && single.result.source == PathSource::LeftNormal);
        assert(single.result.target_y == 130 && single.center.front().y == 179);
        assert(single.center.back().y < 130);
        cv::Mat overlay; cv::cvtColor(camera, overlay, cv::COLOR_GRAY2BGR);
        draw_guidance_path(overlay,left,absent,{}, {},single);
        assert(overlay.at<cv::Vec3b>(200,160) == cv::Vec3b(0,0,0));
        assert(overlay.at<cv::Vec3b>(179,160) == cv::Vec3b(0,255,0));
        blocked = camera.clone(); blocked.row(170).setTo(kRoadInvalid);
        assert(!select_guidance_path(blocked,seed,{}, {},
            {left,path,no_corners,no_types},{absent,no_path,no_corners,no_types},
            H,inverse,cfg,12,3456,50).result.valid);
    }
    // 绘图消费真实候选索引和分类，不改点列；远于前瞻行的拐点也可见。
    const std::vector<cv::Point2f> corner_points{{80, 90}, {240, 80}, {160, 150}};
    const std::vector<BorderTurn> corners{{0, -90}, {1, 90}, {2, -85}};
    const std::vector<CornerType> types{CornerType::Lower, CornerType::Upper, CornerType::Unknown};
    for (bool left_side : {false, true})
    {
        cv::Mat marked(240, 320, CV_8UC3, cv::Scalar(0));
        draw_detected_corners(marked, corner_points, corners, types, left_side);
        const cv::Vec3b color(255, left_side ? 0 : 255, left_side ? 255 : 0);
        for (const auto& point : corner_points)
            assert(marked.at<cv::Vec3b>(static_cast<int>(point.y), static_cast<int>(point.x) + 4) == color);
    }
    cv::Mat unmarked(240, 320, CV_8UC3, cv::Scalar(0));
    draw_detected_corners(unmarked, corner_points, corners, {}, true);
    draw_detected_corners(unmarked, corner_points, {{99, 90}}, {CornerType::Lower}, true);
    draw_detected_corners(unmarked, corner_points, corners,
        std::vector<CornerType>(3, CornerType::Invalid), true);
    draw_detected_corners(unmarked, {{-1, 20}, {20, std::numeric_limits<float>::quiet_NaN()}},
        {{0, 90}, {1, 90}}, {CornerType::Lower, CornerType::Upper}, false);
    assert(cv::norm(unmarked, cv::NORM_INF) == 0);

    // 左右边界/补线与选中中线均为1像素；无效帧保留本帧边界，不画中线。
    const BorderTrace shown_left{{{2, 30}, {2, 10}}, 0, BorderStopReason::ReachedLimit, {}};
    const BorderTrace shown_right{{{38, 30}, {38, 10}}, 0, BorderStopReason::ReachedLimit, {}};
    RoadTrace shown_pair;
    shown_pair.left = {{2, 30}, {2, 10}};
    shown_pair.right = {{38, 30}, {38, 10}};
    shown_pair.center = {{10, 30}, {10, 10}};
    CrossStraightPath shown_cross;
    shown_cross.trace.left = {{15, 30}, {15, 10}};
    shown_cross.trace.right = {{25, 30}, {25, 10}};
    shown_cross.trace.center = {{20, 30}, {20, 10}};
    GuidancePath shown;
    shown.result.target_y = 20;
    for (auto source : {PathSource::ObservedPair, PathSource::CrossStraight,
                        PathSource::None})
        for (bool valid : {false, true})
        {
            shown.result.source = source;
            shown.result.valid = shown.result.target_found = valid;
            shown.result.center_x2 = source == PathSource::ObservedPair ? 20 : 40;
            cv::Mat image(40, 40, CV_8UC3, cv::Scalar(0)), expected = image.clone();
            const bool bridge = valid && source == PathSource::CrossStraight;
            const int lx = bridge ? 15 : 2, rx = bridge ? 25 : 38;
            cv::line(expected, {lx, 30}, {lx, 10}, cv::Scalar(255, 0, 255), 1);
            cv::line(expected, {rx, 30}, {rx, 10}, cv::Scalar(255, 255, 0), 1);
            if (valid && source != PathSource::None)
            {
                const int x = source == PathSource::ObservedPair ? 10 :
                    source == PathSource::CrossStraight ? 20 : 30;
                cv::line(expected, {x, 30}, {x, 10}, cv::Scalar(0, 255, 0), 1);
            }
            cv::line(expected, {0, 20}, {39, 20}, cv::Scalar(0, 0, 255), 1);
            if (valid && source != PathSource::None)
                cv::circle(expected, {shown.result.center_x2, 40}, 4,
                           cv::Scalar(255, 0, 255), cv::FILLED, cv::LINE_8, 1);
            draw_guidance_path(image, shown_left, shown_right, shown_pair, shown_cross, shown);
            assert(cv::norm(image, expected, cv::NORM_INF) == 0);
        }
    // 不再以目标行裁断轮廓；左右可靠范围独立，失效前瞻也不隐藏真实边界。
    BorderTrace loop{{{2, 30}, {12, 10}, {32, 30}}, 0, BorderStopReason::TurnLimit, {}};
    shown.result.valid = false;
    cv::Mat clipped(40, 40, CV_8UC3, cv::Scalar(0)), expected = clipped.clone();
    draw_guidance_path(clipped, loop, {}, shown_pair, shown_cross, shown);
    cv::polylines(expected, loop.points, false, cv::Scalar(255, 0, 255), 1);
    cv::line(expected, {0, 20}, {39, 20}, cv::Scalar(0, 0, 255), 1);
    assert(cv::norm(clipped, expected, cv::NORM_INF) == 0 && loop.points.size() == 3);
    for (int target_y : {-1, 40, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
    {
        shown.result.target_y = target_y;
        clipped.setTo(0); expected.setTo(0);
        draw_guidance_path(clipped, loop, {}, shown_pair, shown_cross, shown);
        cv::polylines(expected, loop.points, false, cv::Scalar(255, 0, 255), 1);
        assert(cv::norm(clipped, expected, cv::NORM_INF) == 0);
    }
    loop.invalid_samples = 1; loop.invalid_side_indices = {2};
    clipped.setTo(0); expected.setTo(0);
    draw_guidance_path(clipped, loop, {}, shown_pair, shown_cross, shown);
    cv::line(expected, {2, 30}, {12, 10}, cv::Scalar(255, 0, 255), 1);
    assert(cv::norm(clipped, expected, cv::NORM_INF) == 0); // 不画无效采样后的尾段。
    auto short_right = shown_right;
    short_right.points.back().y = 15;
    shown.result.target_y = 20;
    clipped.setTo(0);
    draw_guidance_path(clipped, shown_left, short_right, shown_pair, shown_cross, shown);
    assert(clipped.at<cv::Vec3b>(10, 2) == cv::Vec3b(255, 0, 255));
    assert(clipped.at<cv::Vec3b>(10, 3) == cv::Vec3b(0, 0, 0)); // 边线确为1像素。
    assert(clipped.at<cv::Vec3b>(15, 38) == cv::Vec3b(255, 255, 0));
    assert(clipped.at<cv::Vec3b>(14, 38) == cv::Vec3b(0, 0, 0)); // 不延长较短的一侧。
    cv::Mat binary(240, 320, CV_8UC1, cv::Scalar(0));
    binary.colRange(80, 181).setTo(255);
    const StartLine start{true, 189, 80, 180};
    DebugConfig config;
    config.lookahead = 65; // 本场景显式使用189→124，默认行数另有整链检查。
    RoadTrace observed;
    for (int y = 189; y >= 60; --y)
    {
        observed.left.emplace_back(80, y); observed.right.emplace_back(180, y);
        observed.center.emplace_back(130, y);
    }
    CrossStraightPath cross;
    const auto select = [&] {
        return select_guidance_path(binary, start, observed, cross, config, 42, 123456);
    };
    auto p = select();
    assert(p.result.valid && p.result.source == PathSource::ObservedPair);
    assert(p.result.frame == 42 && p.result.timestamp_ms == 123456 && p.result.target_y == 124);
    assert(p.result.center_x2 == 260 && p.result.deviation_x2 == -60);
    assert(p.result.left_visible && p.result.right_visible && p.result.road_width == 101);
    // 双边存在不等于中线可走：前瞻点落在黑色岛心时必须拒绝控制。
    binary.at<unsigned char>(124, 130) = 0;
    assert(!select().result.valid);
    binary.at<unsigned char>(124, 130) = 255;
    cross.candidate = true; cross.entry_y = 140; cross.trace = observed;
    for (auto reason : {CrossReason::Ready, CrossReason::UpperExtension})
    {
        cross.reason = reason;
        p = select();
        assert(p.result.valid && p.result.source == PathSource::CrossStraight);
        assert(p.result.center_x2 == 260 && p.result.target_y == 124);
    }
    for (auto reason : {CrossReason::NoUpper, CrossReason::Blocked, CrossReason::Ambiguous,
                        CrossReason::BadGeometry, CrossReason::BadInput})
    {
        cross.reason = reason;
        p = select();
        assert(!p.result.valid && std::string(p.reason) == "CROSS_WAIT");
    }
    cross.reason = CrossReason::NoUpper; config.lookahead = 10;
    assert(select().result.source == PathSource::ObservedPair);
    config.lookahead = 65; cross = {}; observed = {};
    // 不提供地面几何和当前单侧边界时，不启用法线推断。
    p = select();
    assert(!p.result.valid && p.result.source == PathSource::None);
    assert(p.result.target_y == 124 && std::string(p.reason) == "NO_PAIR");
    config.lookahead = std::numeric_limits<int>::max();
    assert(!select().result.valid && std::string(select().reason) == "BAD_INPUT");
    config.lookahead = 59; // 此组显式选择189−59=130行。
    BorderTrace only_left, missing;
    only_left.stop_reason = BorderStopReason::ReachedLimit;
    for (int y = 189; y >= 60; --y) only_left.points.emplace_back(80, y);
    const auto filtered = process_border(only_left);
    const std::vector<cv::Point2f> empty_path;
    const std::vector<BorderTurn> empty_turns;
    const std::vector<CornerType> empty_types;
    const cv::Mat H = (cv::Mat_<double>(3, 3) << 4.45, 0, -500, 0, 4.45, 800, 0, 0, 1);
    cv::Mat inverse; cv::invert(H, inverse);
    const auto single = select_guidance_path(binary, start, observed, cross,
        {only_left, filtered, empty_turns, empty_types},
        {missing, empty_path, empty_turns, empty_types}, H, inverse, config, 42, 123456);
    assert(single.result.valid && single.result.source == PathSource::LeftNormal);
    assert(std::abs(single.result.center_x2 - 260) <= 1 && single.result.target_y == 130);
    assert(!single.center.empty() && !single.result.left_visible && !single.result.right_visible);
    BorderTrace only_right = only_left;
    for (auto& point : only_right.points) point.x = 180;
    // 这份旧场景右边界x180落在已知车头内；只提供遮挡上方179起的真实支持。
    only_right.points.erase(only_right.points.begin(), only_right.points.begin() + 10);
    const auto right_filtered = process_border(only_right);
    const GuidanceBorder left_view{only_left, filtered, empty_turns, empty_types};
    const GuidanceBorder right_view{only_right, right_filtered, empty_turns, empty_types};
    const GuidanceBorder absent{missing, empty_path, empty_turns, empty_types};
    const auto fallback = [&](const GuidanceBorder& l, const GuidanceBorder& r) {
        return select_guidance_path(binary, start, observed, cross, l, r, H, inverse,
            config, 42, 123456);
    };
    const auto mirrored = fallback(absent, right_view);
    assert(mirrored.result.valid && mirrored.result.source == PathSource::RightNormal);
    assert(std::abs(mirrored.result.center_x2 - 260) <= 1);
    // 单边可靠中线只到131时保留显示，但不补造固定130目标。
    auto short_left = only_left;
    short_left.points.resize(59); // 189…131，固定目标130不可达。
    const auto short_filtered = process_border(short_left);
    const auto nearer = fallback({short_left, short_filtered, empty_turns, empty_types}, absent);
    assert(!nearer.result.valid && !nearer.center.empty()); // 不能改取131。
    assert(nearer.result.target_y == 130);
    assert(nearer.result.frame == 42 && nearer.result.timestamp_ms == 123456);
    assert(!fallback(left_view, right_view).result.valid); // 两侧都完整却配对失败，不凭一侧猜测。
    RoadTrace short_pair;
    for (int y = 189; y >= 130; --y)
    {
        short_pair.left.emplace_back(80, y); short_pair.right.emplace_back(180, y);
        short_pair.center.emplace_back(130, y);
    }
    const auto select_short_pair = [&](const GuidanceBorder& l, const GuidanceBorder& r) {
        return select_guidance_path(binary, start, short_pair, cross, l, r, H, inverse,
            config, 42, 123456);
    };
    const auto paired_near = select_short_pair(left_view, right_view);
    assert(paired_near.result.valid && paired_near.result.source == PathSource::ObservedPair);
    assert(paired_near.result.target_y == 130 && paired_near.result.center_x2 == 260);
    assert(paired_near.result.road_width == 101 && paired_near.result.frame == 42);
    auto too_short_pair = short_pair;
    too_short_pair.left.resize(40); too_short_pair.right.resize(40); too_short_pair.center.resize(40);
    assert(!select_guidance_path(binary, start, too_short_pair, cross, left_view, right_view,
        H, inverse, config, 42, 123456).result.valid); // 40个点仅39行前瞻，不得差一行放行。
    // 双边已覆盖固定130时优先使用实测配对，并保留该配对的完整长度。
    const auto longer_single = select_short_pair(left_view, absent);
    assert(longer_single.result.source == PathSource::ObservedPair && longer_single.result.target_y == 130);
    binary.row(150).setTo(0);
    assert(!select_short_pair(left_view, right_view).result.valid); // 不跨黑区拼接近目标。
    binary.colRange(80, 181).setTo(255);
    auto blocked_pair = short_pair;
    for (int y = 129; y >= 60; --y)
    {
        blocked_pair.left.emplace_back(80, y); blocked_pair.right.emplace_back(180, y);
        blocked_pair.center.emplace_back(130, y);
    }
    binary.at<unsigned char>(124, 130) = 0;
    const auto blocked_target = select_guidance_path(binary, start, blocked_pair, cross,
        left_view, right_view, H, inverse, config, 42, 123456);
    assert(blocked_target.result.valid && blocked_target.result.target_y == 130);
    for (const auto point : blocked_target.center) assert(point.y > 124);
    binary.at<unsigned char>(124, 130) = 255;
    config.lookahead = 10;
    const auto explicit_short = fallback({short_left, short_filtered, empty_turns, empty_types}, absent);
    assert(explicit_short.result.valid && !explicit_short.center.empty() && explicit_short.result.target_y == 179);
    config.lookahead = 59;
    binary.row(150).setTo(0);
    assert(!fallback(left_view, absent).result.valid); // 不穿过黑色岛心。
    binary.colRange(80, 181).setTo(255);
    const std::vector<BorderTurn> lower{{15, -90}};
    const std::vector<CornerType> lower_type{CornerType::Lower};
    const auto before_corner = fallback({only_left, filtered, lower, lower_type}, absent);
    assert(!before_corner.result.valid); // 角前只到约145，不能凑固定130目标。
    const auto farther_corner = fallback({only_left, filtered, {{20,-90}}, lower_type}, absent);
    assert(farther_corner.result.valid && farther_corner.result.target_y == 130);
    assert(farther_corner.center.back().y >= filtered[20].y); // 不沿角后支路补线。
    BorderTrace invalid_tail = only_left;
    invalid_tail.invalid_samples = 1; invalid_tail.invalid_side_indices = {60};
    const auto before_clip = fallback({invalid_tail, filtered, empty_turns, empty_types}, absent);
    assert(before_clip.result.valid && before_clip.result.target_y == 130);
    invalid_tail.invalid_side_indices = {59};
    const auto before_target = fallback({invalid_tail, filtered, empty_turns, empty_types}, absent);
    assert(!before_target.result.valid && !before_target.center.empty());
    invalid_tail.invalid_side_indices = {50};
    assert(!fallback({invalid_tail, filtered, empty_turns, empty_types}, absent).result.valid);
    invalid_tail.invalid_side_indices = {30}; // 近端不足40行，不能靠末端外推凑够。
    assert(!fallback({invalid_tail, filtered, empty_turns, empty_types}, absent).result.valid);
    cross.candidate = true; cross.entry_y = 140; cross.reason = CrossReason::NoUpper;
    assert(!fallback(left_view, absent).result.valid); // 不绕过十字等待。
    assert(!select_short_pair(left_view, right_view).result.valid); // 近目标也不能绕过。
    cross.reason = CrossReason::Ready;
    for (int y = 189; y >= 60; --y)
    {
        cross.trace.left.emplace_back(80, y); cross.trace.right.emplace_back(180, y);
        cross.trace.center.emplace_back(130, y);
    }
    assert(fallback(left_view, absent).result.source == PathSource::CrossStraight);
    cross = {};
    assert(!select_guidance_path(binary, start, observed, cross, left_view, absent,
        {}, {}, config, 42, 123456).result.valid);
    cv::Mat single_overlay(240, 320, CV_8UC3, cv::Scalar(0));
    draw_guidance_path(single_overlay, only_left, {}, observed, cross, single);
    assert(single_overlay.at<cv::Vec3b>(130, 130) == cv::Vec3b(255, 0, 255));
    assert(single_overlay.at<cv::Vec3b>(130, 0) == cv::Vec3b(0, 0, 255));
    assert(single_overlay.at<cv::Vec3b>(60, 80) == cv::Vec3b(255, 0, 255));
    assert(single_overlay.at<cv::Vec3b>(59, 80) == cv::Vec3b(0, 0, 0));
    std::cout << "PASS: scan/cross selection, on-demand single boundary and thin display\n";
}
