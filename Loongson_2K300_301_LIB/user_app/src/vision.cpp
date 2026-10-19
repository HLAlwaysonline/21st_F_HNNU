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
            CrossTracker cross_tracker;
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
                {
                    ring_tracker = RingTracker{};
                    cross_tracker = CrossTracker{};
                }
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

                // 地面诊断只在日志采样时计算；实际可信段法线仍在guidance中逐帧校验。
                if (frame_number == 0 || timestamp_ms - last_ground_log_ms >= 1000)
                {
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
                ElementDiagnostic diagnostic = diagnose_elements(trace, start, config);
                diagnostic.frame = frame_number + 1;
                diagnostic.threshold_used = static_cast<int>(std::lround(used_threshold));
                const CrossStraightPath cross = cross_tracker.update(
                    binary, start, left_path, right_path,
                    cross_entry_corner(left_path, left_corners, left_corner_types),
                    cross_entry_corner(right_path, right_corners, right_corner_types),
                    config, ring_status.phase, diagnostic.frame, timestamp_ms, kBorderTopY);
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
                    draw_guidance_path(overlay, left_path, right_path, trace, cross, guidance);
                    cv::putText(overlay, std::string("GUIDE ") + guidance.reason,
                        cv::Point(5, 14), cv::FONT_HERSHEY_SIMPLEX, 0.35,
                        path.valid ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255), 1);
                    cv::putText(overlay, std::string("CROSS ") + cross_reason_name(cross.reason),
                        cv::Point(5, 28), cv::FONT_HERSHEY_SIMPLEX, 0.35,
                        cv::Scalar(255, 255, 255), 1);
                    const std::string deviation_text = path.valid
                        ? cv::format("DEV %+.1f", path.deviation_x2 / 2.0) : "DEV INVALID";
                    cv::putText(overlay, deviation_text + " F" + std::to_string(diagnostic.frame),
                        cv::Point(5, 235), cv::FONT_HERSHEY_SIMPLEX, 0.4,
                        cv::Scalar(255, 255, 255), 1);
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
                        cv::Mat trace_debug;
                        cv::cvtColor(binary, trace_debug, cv::COLOR_GRAY2BGR);
                        draw_guidance_path(trace_debug, left_path, right_path, trace, cross, guidance);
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
