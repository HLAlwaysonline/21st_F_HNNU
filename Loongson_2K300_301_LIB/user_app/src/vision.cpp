#include "vision.hpp"
#include "vision_ring.hpp"
#include "vision_cross.hpp"
#include "vision_guidance.hpp"
#include "vision_debug_server.hpp"
#include "lq_camera_ex.hpp"
#include "lq_net_image_trans.hpp"
#include "lq_signal_handle.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <chrono>

namespace vision
{
namespace
{
RingBoundaryEvidence ring_evidence(
    const std::vector<cv::Point2f>& path, const BorderTrace& raw,
    const std::vector<BorderTurn>& turns, const std::vector<CornerType>& types)
{
    RingBoundaryEvidence result;
    result.samples = path.size();
    result.invalid_samples = raw.invalid_samples;
    result.corners = types.size();
    if (!types.empty()) result.first_corner = types.front();
    for (const auto& turn : turns)
        if (std::abs(turn.angle_deg) > 10) result.turn_sum_deg += std::abs(turn.angle_deg);
    return result;
}

// 绘制轮廓
void draw_border(cv::Mat& image, const std::vector<cv::Point2f>& path,
                 const cv::Scalar& color)
    {
        std::vector<cv::Point> pixels;
        pixels.reserve(path.size());
        for (const auto& p : path)
            pixels.emplace_back(static_cast<int>(std::lround(p.x)),
                                static_cast<int>(std::lround(p.y)));
        if (pixels.size() > 1) cv::polylines(image, pixels, false, color, 1);
    }

// 绘制路径
void draw_path(cv::Mat& image, const std::vector<cv::Point2f>& left,
               const std::vector<cv::Point2f>& right, const RoadTrace& trace)
    {
        draw_border(image, left, cv::Scalar(255, 0, 255)); // 紫色：滤波重采样左轮廓
        draw_border(image, right, cv::Scalar(255, 255, 0)); // 青色：滤波重采样右轮廓
        if (trace.center.size() > 1)
            cv::polylines(image, trace.center, false, cv::Scalar(0, 255, 0), 1);
    }

// 灰色是未采用的原始尾段，橙色点是读不到侧方像素时所在的位置。
void draw_invalid_samples(cv::Mat& image, const BorderTrace& border)
    {
        const std::size_t count = observed_border_size(border);
        if (count == border.points.size()) return;
        for (std::size_t i = count + 1; i < border.points.size(); ++i)
            cv::line(image, border.points[i - 1], border.points[i],
                     cv::Scalar(100, 100, 100), 1);
        for (const auto index : border.invalid_side_indices)
            if (index < border.points.size())
                cv::circle(image, border.points[index], 1, cv::Scalar(0, 165, 255), -1);
    }
}
//========在二值图像中查找起始线=========
StartLine find_start_line(
    const cv::Mat& binary,
    int bottom_skip,
    int min_width
    )
    {
        StartLine result;

        if (binary.empty() ||
            binary.type() != CV_8UC1 ||
            bottom_skip < 0 ||
            bottom_skip >= binary.rows ||
            min_width <= 0)
        {
            return result;
        }

        result.y = binary.rows - 1 - bottom_skip;
        const int image_center = binary.cols / 2;

        int best_width = 0;
        int best_distance = binary.cols + 1;

        for (int x = 0; x < binary.cols;)
        {
            if (binary.at<unsigned char>(result.y, x) == 0)
            {
                ++x;
                continue;
            }

            const int left = x;

            while (x < binary.cols &&
                binary.at<unsigned char>(result.y, x) != 0)
            {
                ++x;
            }

            const int right = x - 1;
            const int width = right - left + 1;
            const int distance =
                std::abs((left + right) / 2 - image_center);

            if (width >= min_width &&
                (width > best_width ||
                (width == best_width && distance < best_distance)))
            {
                result.valid = true;
                result.left_x = left;
                result.right_x = right;
                best_width = width;
                best_distance = distance;
            }
        }

        return result;
    }




//========捕获图像并保存为 vision_gray.png 和 vision_binary.png=========
bool capture_and_save()
     {
        try
        {
            lq_camera_ex camera
            (
                320,
                240,
                120,
                LQ_CAMERA_0CPU_MJPG,
                "/dev/video0"
            );

            if (!camera.is_cam_opened())
            {
                std::cerr << "[vision] camera open failed\n";
                return false;
            }

            cv::Mat gray = camera.get_frame_gray();

            if (gray.empty())
            {
                std::cerr << "[vision] empty camera frame\n";
                return false;
            }

            if (gray.cols != 320
                || gray.rows != 240
                || gray.type() != CV_8UC1)
            {
                std::cerr << "[vision] unexpected frame format\n";
                return false;
            }

            // 按当前摄像头安装方向，将采集画面旋转 180 度
            cv::Mat rotated;
            cv::rotate(gray, rotated, cv::ROTATE_180);
            gray = rotated;

            cv::Mat binary;
            const double otsu_threshold = cv::threshold(
                    gray,
                    binary,
                    0.0,
                    255,
                    cv::THRESH_BINARY | cv::THRESH_OTSU
                );

            const bool gray_saved =
                cv::imwrite("vision_gray.png", gray);
            const bool binary_saved =
                cv::imwrite("vision_binary.png", binary);

            if (!gray_saved || !binary_saved)
            {
                std::cerr << "[vision] image save failed\n";
                return false;
            }

            return true;
        }
        
        catch (const cv::Exception& error)
        {
            std::cerr
                << "[vision] OpenCV error: "
                << error.what()
                << '\n';
            return false;
        }
     }

//========通过 HTTP 流式传输旋转后的灰度图像=========
bool stream_gray_http(void (*on_frame)())
    {
        try
        {
            lq_camera_ex camera(
                320, 240, 60, // 暂降至60帧，减轻采集、视觉处理和图传负担。
                LQ_CAMERA_0CPU_MJPG,
                "/dev/video0"
            );

            if (!camera.is_cam_opened())
            {
                std::cerr << "[vision] camera open failed\n";
                return false;
            }

            lq_http_image_server raw_server(8080);
            lq_http_image_server debug_stream(8081);
            DebugServer debug_control(ls_system_running);
            if (!raw_server.is_running() || !debug_stream.is_running() ||
                !debug_control.start())
            {
                std::cerr << "[vision] debug services 8080/8081/8091 start failed\n";
                return false;
            }

            std::uint64_t frame_number = 0;
            RingTracker ring_tracker;
            DebugConfig ring_config = debug_control.config();
            int last_ring_code = -1;
            std::uint64_t last_ring_log_ms = 0;
            CrossReason last_cross_reason = CrossReason::BadInput;
            std::uint64_t last_cross_log_ms = 0;
            std::uint64_t last_guidance_log_ms = 0;


            // 对应当前固定安装姿态、320×240、已旋转180度的图像。
            const std::vector<cv::Point2f> ground_corners = {
                {134.49f, 125.89f},
                {177.63f, 124.57f},
                {184.23f, 148.47f},
                {129.40f, 151.15f}
            };

            const cv::Mat ground_H = vision::make_ground_homography(
                ground_corners, 200.0f, 125.0f);
            // 用户于2026-10-17实测确认：44.5cm=445mm，不是棋盘宽度。
            constexpr float kRoadWidthMm = 445.0f;

            if (ground_H.empty())
            {
                std::cerr << "[ground] homography initialization failed\n";
                return false;
            }

            std::cout << "[ground] mm coordinates are not vehicle deviation; "
                         "validated normal paths use image-pixel DEV, no automatic motor output\n";
            const cv::Mat ground_to_image = ground_H.inv();

            std::uint64_t last_ground_log_ms = 0;

            const auto log_ground_side =
                [](const char* side, const vision::BorderTrace& raw,
                   const std::vector<cv::Point2f>& ground,
                   const std::vector<cv::Point2f>& sampled,
                   const std::vector<cv::Point2f>& normal)
            {
                std::cout << "[ground] " << side
                          << " raw=" << raw.points.size()
                          << " observed=" << observed_border_size(raw)
                          << " kept=" << ground.size()
                          << " sampled=" << sampled.size()
                          << " normal=" << normal.size()
                          << " raw_stop=" << static_cast<int>(raw.stop_reason);

                if (ground.empty())
                {
                    std::cout << " EMPTY\n";
                    return;
                }

                double max_step_mm = 0;

                for (std::size_t i = 1; i < ground.size(); ++i)
                {
                    const double step = std::hypot(
                        static_cast<double>(ground[i].x) - ground[i - 1].x,
                        static_cast<double>(ground[i].y) - ground[i - 1].y);

                    if (step > max_step_mm)
                        max_step_mm = step;
                }

                std::cout << " first_mm=" << ground.front()
                          << " last_mm=" << ground.back()
                          << " max_step_mm=" << max_step_mm << '\n';
            };

            while (ls_system_running.load())
            {
                cv::Mat gray = camera.get_frame_gray();
                if (gray.empty())
                {
                    continue;
                }

                if (gray.cols != 320 ||
                    gray.rows != 240 ||
                    gray.type() != CV_8UC1)
                {
                    std::cerr << "[vision] unexpected frame format\n";
                    return false;
                }
                const auto timestamp_ms = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());

                cv::Mat upright;
                cv::rotate(gray, upright, cv::ROTATE_180);
                if (on_frame) on_frame();

                const DebugConfig config = debug_control.config();
                // 输入图/起点配置变化时不继承此前的环岛阶段。
                if (config.threshold != ring_config.threshold ||
                    config.auto_threshold != ring_config.auto_threshold ||
                    config.bottom_skip != ring_config.bottom_skip ||
                    config.min_width != ring_config.min_width)
                    ring_tracker = RingTracker{};
                ring_config = config;
                cv::Mat binary;
                const double used_threshold = cv::threshold(    
                    upright, binary, config.auto_threshold ? 0.0 : config.threshold,
                    255, cv::THRESH_BINARY |
                    (config.auto_threshold ? cv::THRESH_OTSU : 0));
                const StartLine start = find_start_line(binary, config.bottom_skip, config.min_width);
                // ponytail: 60是当前安装画面的调试上界，换安装位置后需重新验证。
                constexpr int kBorderTopY = 60;
                BorderTrace left_border;
                BorderTrace right_border;
                trace_borders(binary, start, left_border, right_border, kBorderTopY);

                // 仅地面诊断支路，不将毫米坐标接入像素DEV。
                std::vector<cv::Point2f> left_ground;
                std::vector<cv::Point2f> right_ground;

                if (start.valid && start.y >= kBorderTopY)
                {
                    const cv::Rect ground_roi(
                        0,
                        kBorderTopY,
                        binary.cols,
                        start.y - kBorderTopY + 1);

                    left_ground = vision::project_border_to_ground(
                        left_border, ground_H, ground_roi, binary.size());

                    right_ground = vision::project_border_to_ground(
                        right_border, ground_H, ground_roi, binary.size());
                }

                // 毫米处理仍是诊断支路；不将棋盘地面坐标直接混入像素DEV。
                const auto left_ground_path = process_ground_border(left_ground);
                const auto right_ground_path = process_ground_border(right_ground);
                const auto left_normal = make_ground_centerline(
                    left_ground_path, kRoadWidthMm, true);
                const auto right_normal = make_ground_centerline(
                    right_ground_path, kRoadWidthMm, false);

                // 每帧投影，但最多每秒打印一次。
                if (frame_number == 0 ||
                    timestamp_ms - last_ground_log_ms >= 1000)
                {
                    last_ground_log_ms = timestamp_ms;

                    const char* state = !start.valid ? "NO_START" :
                        start.y < kBorderTopY ? "START_ABOVE_TOP" : "ROI_OK";

                    std::cout << "[ground] frame=" << frame_number + 1
                              << " state=" << state
                              << " start_y=" << start.y << '\n';

                    log_ground_side("L", left_border, left_ground, left_ground_path, left_normal);
                    log_ground_side("R", right_border, right_ground, right_ground_path, right_normal);
                }

        
                const auto left_path = process_border(left_border);// 处理左轮廓
                const auto right_path = process_border(right_border);// 处理右轮廓
                const auto left_turns = calculate_border_turns(left_path);// 计算左轮廓转角
                const auto right_turns = calculate_border_turns(right_path);// 计算右轮廓转角
                const auto left_corners =find_corner_candidates(left_turns, true);// 筛选左轮廓拐点
                const auto right_corners =find_corner_candidates(right_turns, false);// 筛选右轮廓拐点
                // 每帧计算分类，不依赖上位机是否连接。
                const auto left_corner_types =
                    classify_corners(left_path, left_corners);
                // 每帧计算分类，不依赖上位机是否连接。
                const auto right_corner_types =
                    classify_corners(right_path, right_corners);
                const RingObservation ring_observation{
                    start.valid,
                    ring_evidence(left_path, left_border, left_turns, left_corner_types),
                    ring_evidence(right_path, right_border, right_turns, right_corner_types)};
                const RingStatus ring_status = ring_tracker.update(
                    ring_observation, frame_number + 1, timestamp_ms);
                const int ring_code = ring_reference_code(ring_status);
                if (ring_code != last_ring_code || timestamp_ms - last_ring_log_ms >= 1000)
                {
                    last_ring_code = ring_code;
                    last_ring_log_ms = timestamp_ms;
                    std::cout << "[ring] frame=" << frame_number + 1
                              << " code=" << ring_code
                              << " side=" << static_cast<int>(ring_status.side)
                              << " phase=" << ring_phase_name(ring_status.phase)
                              << " fault=" << ring_fault_reason_name(ring_status.fault_reason)
                              << " observed=" << ring_status.observation_valid
                              << " turn_sum=" << ring_observation.left.turn_sum_deg
                              << ',' << ring_observation.right.turn_sum_deg << '\n';
                }
                // 每帧计算路径，不依赖上位机是否连接。
                const RoadTrace trace = make_road_trace(
                    left_border, right_border, left_path, right_path,
                    start, binary.cols, config);
                // 20像素是初始诊断警戒值，后面根据实际图像调整。
                const TraceQuality quality = analyze_trace_quality(
                    trace, binary.cols, 20);
                ElementDiagnostic diagnostic = diagnose_elements(trace, start, config);
                diagnostic.frame = frame_number + 1;
                diagnostic.threshold_used = static_cast<int>(std::lround(used_threshold));
                const CrossStraightPath cross = recover_cross_straight(
                    binary, start, left_path, right_path,
                    cross_entry_corner(left_path, left_corners, left_corner_types),
                    cross_entry_corner(right_path, right_corners, right_corner_types),
                    config, ring_status.phase, kBorderTopY);
                const GuidancePath guidance = select_guidance_path(
                    binary, start, trace, cross,
                    {left_border, left_path, left_corners, left_corner_types},
                    {right_border, right_path, right_corners, right_corner_types},
                    ring_status, ground_H, kRoadWidthMm, config, diagnostic.frame,
                    timestamp_ms, kBorderTopY);
                const VisionResult& path = guidance.result;
                if (frame_number == 0 || timestamp_ms - last_guidance_log_ms >= 1000)
                {
                    last_guidance_log_ms = timestamp_ms;
                    std::cout << "[guide] frame=" << diagnostic.frame
                              << " source=" << guidance.reason << " valid=" << path.valid
                              << " target_y=" << path.target_y
                              << " deviation_px=" << (path.valid ? path.deviation_x2 / 2.0 : 0)
                              << " ring=" << ring_code << '\n';
                }
                if (cross.reason != last_cross_reason || timestamp_ms - last_cross_log_ms >= 1000)
                {
                    last_cross_reason = cross.reason;
                    last_cross_log_ms = timestamp_ms;
                    std::cout << "[cross] frame=" << diagnostic.frame
                              << " reason=" << cross_reason_name(cross.reason)
                              << " ring=" << ring_phase_name(ring_status.phase)
                              << " candidate=" << cross.candidate << " entry_y=" << cross.entry_y
                              << " exit_y=" << cross.exit_y
                              << " upper=" << cross.corners.upper_left << ',' << cross.corners.upper_right
                              << " selected=" << (path.source == PathSource::CrossStraight) << '\n';
                }

                debug_control.publish(diagnostic, path, config);
                // 跟踪与路径逐帧计算，叠加图只在需要图传的帧上绘制。
                if (frame_number % 4 == 0 &&
                    (frame_number == 0 || debug_stream.has_clients()))
                {
                    cv::Mat overlay;
                    cv::cvtColor(upright, overlay, cv::COLOR_GRAY2BGR);
                    const int target_y = start.y - config.lookahead;
                    if (start.y >= 0)
                        cv::line(overlay, cv::Point(0, start.y),
                                 cv::Point(binary.cols - 1, start.y),
                                 cv::Scalar(255, 0, 0), 1);
                    cv::line(overlay, cv::Point(0, kBorderTopY),
                             cv::Point(binary.cols - 1, kBorderTopY),
                             cv::Scalar(140, 140, 140), 1);
                    if (target_y >= 0)
                        cv::line(overlay, cv::Point(0, target_y),
                                 cv::Point(binary.cols - 1, target_y),
                                 cv::Scalar(180, 180, 180), 1);
                    if (start.valid)
                    {
                        cv::circle(overlay, cv::Point(start.left_x, start.y),
                                   3, cv::Scalar(255, 0, 255), -1);
                        cv::circle(overlay, cv::Point(start.right_x, start.y),
                                   3, cv::Scalar(255, 255, 0), -1);
                    }
                    draw_invalid_samples(overlay, left_border);
                    draw_invalid_samples(overlay, right_border);
                    const auto left_normal_pixels = ground_path_to_image(
                        left_normal, ground_to_image, binary.size());
                    const auto right_normal_pixels = ground_path_to_image(
                        right_normal, ground_to_image, binary.size());
                    // 蓝线仅为候选；绿色是原双边视图，金色才是选中的单边推断。
                    draw_border(overlay, left_normal_pixels, cv::Scalar(255, 100, 0));
                    draw_border(overlay, right_normal_pixels, cv::Scalar(255, 100, 0));
                    draw_path(overlay, left_path, right_path, trace);// 绘制路径
                    draw_border(overlay, guidance.center, cv::Scalar(0, 215, 255));
                    if (cross.reason == CrossReason::Ready && cross.trace.center.size() > 1)
                    {
                        const auto& c = cross.corners;
                        cv::line(overlay, c.lower_left, c.upper_left, cv::Scalar(255, 0, 255), 2);
                        cv::line(overlay, c.lower_right, c.upper_right, cv::Scalar(255, 255, 0), 2);
                        for (const auto& p : {c.upper_left, c.upper_right})
                        {
                            cv::circle(overlay, p, 4, cv::Scalar(255, 255, 255), 1);
                            cv::putText(overlay, "U4", p + cv::Point2f(3, -3),
                                cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(255, 255, 255), 1);
                        }
                        cv::polylines(overlay, cross.trace.center, false, cv::Scalar(255, 255, 255), 2);
                    }
                    // 绘制拐点
                    const auto draw_corners =
                        [&](const std::vector<cv::Point2f>& points,
                            const std::vector<BorderTurn>& corners,
                            const std::vector<CornerType>& types,
                            const cv::Scalar& color)
                        {
                            // 候选与分类必须一一对应。
                            if (types.size() != corners.size())
                                return;

                            for (std::size_t i = 0; i < corners.size(); ++i)
                            {
                                const auto& corner = corners[i];

                                if (corner.point_index >= points.size())
                                    continue;

                                const auto& p = points[corner.point_index];

                                if (!std::isfinite(p.x) || !std::isfinite(p.y))
                                    continue;

                                // 这里只读取逐帧分类结果，不重新执行分类。
                                const CornerType type = types[i];
                                const char* type_text =
                                    type == CornerType::Lower ? "D" :
                                    type == CornerType::Upper ? "U" :
                                    type == CornerType::Invalid ? "X" : "?";

                                const cv::Point pixel(
                                    static_cast<int>(std::lround(p.x)),
                                    static_cast<int>(std::lround(p.y)));

                                cv::circle(overlay, pixel, 5, color, 2);

                                cv::putText(
                                    overlay,
                                    cv::format("%s %+.0f", type_text, corner.angle_deg),
                                    pixel + cv::Point(6, -6),
                                    cv::FONT_HERSHEY_SIMPLEX,
                                    0.3,
                                    cv::Scalar(255, 255, 255),
                                    1);
                            }
                        };
                    // 绘制左轮廓拐点
                    draw_corners(
                        left_path, left_corners, left_corner_types,
                        cv::Scalar(255, 0, 255));
                    // 绘制右轮廓拐点   
                    draw_corners(
                        right_path, right_corners, right_corner_types,
                        cv::Scalar(255, 255, 0));

                    cv::putText(
                    overlay,
                    cv::format(
                        "B L:%d I:%d S:%d R:%d I:%d S:%d",
                        static_cast<int>(left_border.points.size()),
                        left_border.invalid_samples,
                        static_cast<int>(left_border.stop_reason),
                        static_cast<int>(right_border.points.size()),
                        right_border.invalid_samples,
                        static_cast<int>(right_border.stop_reason)),
                    cv::Point(5, 72),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.35,
                    cv::Scalar(255, 255, 255),
                    1);

                    cv::putText(overlay,
                        cv::format("P L:%d R:%d ROW:%d",
                            static_cast<int>(left_path.size()),
                            static_cast<int>(right_path.size()),
                            static_cast<int>(trace.center.size())),
                        cv::Point(5, 84), cv::FONT_HERSHEY_SIMPLEX, 0.35,
                        cv::Scalar(255, 255, 255), 1);
                    const auto peak_text =
                        [](const std::vector<BorderTurn>& turns) -> std::string
                    {
                        if (turns.empty())
                            return "NA";

                        float peak = turns.front().angle_deg;

                        for (const auto& turn : turns)
                        {
                            if (std::abs(turn.angle_deg) > std::abs(peak))
                                peak = turn.angle_deg;
                        }

                        return cv::format("%+.1f", peak);
                    };

                    const std::string angle_text =
                        "A L:" + peak_text(left_turns) +
                        " R:" + peak_text(right_turns);

                     // 显示拐点候选数量
                    cv::putText(
                        overlay,
                        angle_text,
                        cv::Point(5, 98),
                        cv::FONT_HERSHEY_SIMPLEX,
                        0.35,
                        cv::Scalar(255, 255, 255),
                        1);

                    // ↓ 在这里新增：显示拐点候选数量
                    cv::putText(
                        overlay,
                        cv::format("K L:%d R:%d",
                            static_cast<int>(left_corners.size()),
                            static_cast<int>(right_corners.size())),
                        cv::Point(5, 112),
                        cv::FONT_HERSHEY_SIMPLEX,
                        0.35,
                        cv::Scalar(255, 255, 255),
                        1);

                    cv::putText(overlay,
                        cv::format("OBS L:%d R:%d (I orange)",
                            static_cast<int>(observed_border_size(left_border)),
                            static_cast<int>(observed_border_size(right_border))),
                        cv::Point(5, 126), cv::FONT_HERSHEY_SIMPLEX, 0.3,
                        cv::Scalar(0, 165, 255), 1);
                    cv::putText(overlay,
                        cv::format("N L:%d R:%d W:445mm",
                            static_cast<int>(left_normal_pixels.size()),
                            static_cast<int>(right_normal_pixels.size())),
                        cv::Point(5, 140), cv::FONT_HERSHEY_SIMPLEX, 0.3,
                        cv::Scalar(255, 100, 0), 1);

                    cv::putText(overlay,
                        cv::format("RING %s%d %s %s %s",
                            ring_status.side == RingSide::Left ? "L" :
                            ring_status.side == RingSide::Right ? "R" : "-", ring_code,
                            ring_phase_name(ring_status.phase),
                            ring_status.observation_valid ? "OBS" : "WAIT",
                            ring_status.phase == RingPhase::Fault ?
                                ring_fault_reason_name(ring_status.fault_reason) : ""),
                        cv::Point(5, 154), cv::FONT_HERSHEY_SIMPLEX, 0.3,
                        cv::Scalar(0, 200, 255), 1);

                    cv::putText(overlay,
                        std::string("CROSS ") + cross_reason_name(cross.reason) +
                            (path.source == PathSource::CrossStraight ? " SELECTED" : ""),
                        cv::Point(5, 168), cv::FONT_HERSHEY_SIMPLEX, 0.3,
                        cv::Scalar(255, 255, 255), 1);
                    cv::putText(overlay, std::string("GUIDE ") + guidance.reason,
                        cv::Point(5, 182), cv::FONT_HERSHEY_SIMPLEX, 0.3,
                        cv::Scalar(0, 215, 255), 1);

                    // 测试用
                    // 下面继续保留原来的 if (frame_number == 0) 和测试代码
                    if (frame_number == 0)
                    {
                        // 构造一张直道：第3～8列为白色。
                        cv::Mat sample(8, 12, CV_8UC1, cv::Scalar(0));
                        sample.colRange(3, 9).setTo(255);

                        StartLine sample_start;
                        sample_start.valid = true;
                        sample_start.y = 6;
                        sample_start.left_x = 3;
                        sample_start.right_x = 8;
                        BorderTrace test_left;
                        BorderTrace test_right;
                        trace_borders(sample, sample_start, test_left, test_right, 0);
                        const auto test_left_path = process_border(test_left);
                        const auto test_right_path = process_border(test_right);
                        DebugConfig test_config;
                        test_config.min_width = 1;
                        const RoadTrace test_trace = make_road_trace(
                            test_left, test_right, test_left_path, test_right_path,
                            sample_start, sample.cols, test_config);
                        const VisionResult test_result = make_vision_result(
                            test_trace, sample_start, 2, sample.cols, 1, 0);

                        if (test_left.points.size() != 7 ||
                            test_right.points.size() != 7 ||
                            test_left.stop_reason != BorderStopReason::ReachedTop ||
                            test_right.stop_reason != BorderStopReason::ReachedTop ||
                            test_left_path.size() != 3 || test_right_path.size() != 3 ||
                            test_trace.center.size() != 7 || !test_result.valid ||
                            test_result.center_x2 != 11)
                        {
                            std::cerr << "[vision] border/path self-check failed\n";
                            return false;
                        }

                        std::cout
                            << "[vision] border/path self-check passed"
                            << "\n[vision] border:"
                            << " L_points=" << left_border.points.size()
                            << " L_invalid=" << left_border.invalid_samples
                            << " L_stop=" << static_cast<int>(left_border.stop_reason)
                            << " R_points=" << right_border.points.size()
                            << " R_invalid=" << right_border.invalid_samples
                            << " R_stop=" << static_cast<int>(right_border.stop_reason)
                            << '\n';
                    }
                    if (diagnostic.target_left >= 0)
                    {
                        cv::circle(overlay,
                            cv::Point(diagnostic.target_left, diagnostic.target_y),
                            4, cv::Scalar(255, 0, 255), -1);
                        cv::circle(overlay,
                            cv::Point(diagnostic.target_right, diagnostic.target_y),
                            4, cv::Scalar(255, 255, 0), -1);
                    }
                    if (path.valid)
                        cv::circle(overlay,
                            cv::Point(path.center_x2 / 2, path.target_y),
                            4, cv::Scalar(255, 255, 255), -1);
                    static const char* names[] = {"NORMAL", "CROSS?", "LEFT RING?",
                                                   "RIGHT RING?", "NO TARGET"};
                    const char* scene_name = path.source == PathSource::CrossStraight ? "CROSS STRAIGHT" :
                        cross.candidate ? (path.valid ? "CROSS AHEAD" : "CROSS WAIT") :
                        path.source == PathSource::LeftNormal || path.source == PathSource::RightNormal ?
                        "SINGLE BORDER" : names[diagnostic.candidate];
                    cv::putText(overlay, scene_name,
                        cv::Point(5, 18), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        cv::Scalar(40, 255, 40), 1);
                    cv::putText(overlay, "F" + std::to_string(diagnostic.frame),
                        cv::Point(240, 18), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                        cv::Scalar(40, 255, 40), 1);
                    const std::string deviation_text = path.valid
                        ? cv::format("DEV %+.1f", path.deviation_x2 / 2.0)
                        : "DEV INVALID";
                    cv::putText(overlay, deviation_text, cv::Point(5, 235),
                        cv::FONT_HERSHEY_SIMPLEX, 0.42,
                        cv::Scalar(255, 0, 255), 1);
                        // 诊断画面上显示轨迹质量信息
                        const bool quality_warning =
                            !quality.input_ok ||
                            quality.left_clipped_rows > 0 ||
                            quality.right_clipped_rows > 0 ||
                            quality.width_jump_rows > 0;

                        const std::string quality_text = quality.input_ok
                            ? cv::format("Q L:%d R:%d W:%d MAX:%d",
                                        quality.left_clipped_rows,
                                        quality.right_clipped_rows,
                                        quality.width_jump_rows,
                                        quality.max_width_step)
                            : "Q NO TRACE";

                        cv::putText(
                            overlay,
                            quality_text,
                            cv::Point(5, 36),
                            cv::FONT_HERSHEY_SIMPLEX,
                            0.4,
                            quality_warning
                                ? cv::Scalar(0, 165, 255)
                                : cv::Scalar(0, 255, 0),
                            1);// 0,165,255 是橙色，0,255,0 是绿色

                            const char* target_text = "TARGET NOT FOUND";

                            if (path.source == PathSource::CrossStraight)
                            {
                                target_text = "TARGET CROSS BRIDGE";
                            }
                            else if (path.source == PathSource::LeftNormal ||
                                     path.source == PathSource::RightNormal)
                            {
                                target_text = path.source == PathSource::LeftNormal ?
                                    "TARGET LEFT NORMAL" : "TARGET RIGHT NORMAL";
                            }
                            else if (path.target_found)
                            {
                                if (!path.left_visible && !path.right_visible)
                                {
                                    target_text = "TARGET BOTH CLIPPED";
                                }
                                else if (!path.left_visible)
                                {
                                    target_text = "TARGET LEFT CLIPPED";
                                }
                                else if (!path.right_visible)
                                {
                                    target_text = "TARGET RIGHT CLIPPED";
                                }
                                else
                                {
                                    target_text = "TARGET BOTH VISIBLE";
                                }
                            }

                            cv::putText(
                                overlay,
                                target_text,
                                cv::Point(5, 54),
                                cv::FONT_HERSHEY_SIMPLEX,
                                0.4,
                                path.valid
                                    ? cv::Scalar(0, 255, 0)
                                    : cv::Scalar(0, 165, 255),
                                1);
                    if (!debug_stream.push_frame(overlay, 75))
                    {
                        std::cerr << "[vision] debug image push failed\n";
                        return false;
                    }
                }

                            
                if (frame_number == 0)
                    {
                        cv::Mat start_debug;
                        cv::cvtColor(binary, start_debug, cv::COLOR_GRAY2BGR);
                        if (start.y >= 0)
                            cv::line(start_debug, cv::Point(0, start.y),
                                     cv::Point(binary.cols - 1, start.y),
                                     cv::Scalar(255, 0, 0), 1);
                        if (start.valid)
                        {
                            cv::circle(start_debug,
                                cv::Point(start.left_x, start.y), 4,
                                cv::Scalar(255, 0, 255), -1);
                            cv::circle(start_debug,
                                cv::Point(start.right_x, start.y), 4,
                                cv::Scalar(255, 255, 0), -1);
                        }
                        cv::Mat trace_debug = start_debug.clone();
                        draw_invalid_samples(trace_debug, left_border);
                        draw_invalid_samples(trace_debug, right_border);
                        draw_border(trace_debug, ground_path_to_image(
                            left_normal, ground_to_image, binary.size()), cv::Scalar(255, 100, 0));
                        draw_border(trace_debug, ground_path_to_image(
                            right_normal, ground_to_image, binary.size()), cv::Scalar(255, 100, 0));
                        draw_path(trace_debug, left_path, right_path, trace);
                        if (!cv::imwrite("vision_gray.png", upright) ||
                            !cv::imwrite("vision_binary.png", binary) ||
                            !cv::imwrite("vision_start.png", start_debug) ||
                            !cv::imwrite("vision_trace.png", trace_debug))
                        {
                            std::cerr << "[vision] image save failed\n";
                            return false;
                        }
                        std::cout
                            << "[vision] start: valid=" << start.valid
                            << ", y=" << start.y
                            << ", left=" << start.left_x
                            << ", right=" << start.right_x
                            << ", trace_rows=" << trace.center.size() << '\n';
                    }

                // 原图预览也最多发送采集帧率的四分之一。
                if (frame_number % 4 == 0)
                    {
                        if (!raw_server.push_frame(upright, 80))
                        {
                            std::cerr << "[vision] HTTP frame push failed\n";
                            return false;
                        }
                    }

                // 记录帧数
                ++frame_number;
            }
            return true;
        }
        catch (const cv::Exception& error)
        {
            std::cerr << "[vision] OpenCV error: "
                      << error.what() << '\n';
            return false;
        }
        catch (const std::exception& error)
        {
            std::cerr << "[vision] debug service error: "
                      << error.what() << '\n';
            return false;
        }
    }
    
}
