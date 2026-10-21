#include "vision.hpp"
#include "vision_cross.hpp"
#include "vision_guidance.hpp"
#include "vision_debug_server.hpp"
#include "lq_camera_ex.hpp"
#include "lq_net_image_trans.hpp"
#include "lq_signal_handle.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <chrono>

namespace vision
{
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
bool stream_gray_http(void (*on_frame)(),
    const std::function<void(const VisionResult&)>& on_result)
    {
        try
        {
            lq_camera_ex camera(320, 240, 60, LQ_CAMERA_0CPU_MJPG, "/dev/video0");
            if (!camera.is_cam_opened())
            {
                std::cerr << "[vision] camera open failed\n";
                return false;
            }
            lq_http_image_server raw_server(8080), debug_stream(8081);
            DebugServer debug_control(ls_system_running);
            if (!raw_server.is_running() || !debug_stream.is_running() || !debug_control.start())
            {
                std::cerr << "[vision] debug services 8080/8081/8091 start failed\n";
                return false;
            }
            CrossTracker cross_tracker;
            DebugConfig previous_config = debug_control.config();
            std::uint64_t frame_number = 0, last_log_ms = 0;

            // 固定安装姿态的已有点标定；只初始化一次，不逐帧逆透视整幅图。
            const cv::Mat ground_H = make_ground_homography({
                {134.49f, 125.89f}, {177.63f, 124.57f},
                {184.23f, 148.47f}, {129.40f, 151.15f}}, 200.0f, 125.0f);
            cv::Mat ground_inverse;
            if (!ground_H.empty()) cv::invert(ground_H, ground_inverse);

            while (ls_system_running.load())
            {
                cv::Mat gray = camera.get_frame_gray();
                if (gray.empty()) continue;
                if (gray.size() != cv::Size(320, 240) || gray.type() != CV_8UC1)
                {
                    std::cerr << "[vision] unexpected frame format\n";
                    return false;
                }
                const auto started = std::chrono::steady_clock::now();
                const auto timestamp_ms = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        started.time_since_epoch()).count());
                cv::Mat upright;
                cv::rotate(gray, upright, cv::ROTATE_180);
                if (on_frame) on_frame();

                const DebugConfig config = debug_control.config();
                if (config.threshold != previous_config.threshold ||
                    config.auto_threshold != previous_config.auto_threshold ||
                    config.bottom_skip != previous_config.bottom_skip ||
                    config.min_width != previous_config.min_width ||
                    config.lookahead != previous_config.lookahead)
                    cross_tracker = CrossTracker{};
                previous_config = config;

                cv::Mat binary;
                const double threshold = cv::threshold(
                    upright, binary, config.auto_threshold ? 0.0 : config.threshold,
                    255, cv::THRESH_BINARY | (config.auto_threshold ? cv::THRESH_OTSU : 0));
                const auto start = find_start_line(binary, config.bottom_skip, config.min_width);
                const int border_top_y = std::max(0, start.y - kScanRows + 1);
                BorderTrace left_border, right_border;
                trace_borders(binary, start, left_border, right_border, border_top_y);
                const auto left_path = process_border(left_border);
                const auto right_path = process_border(right_border);
                const auto left_corners = find_corner_candidates(calculate_border_turns(left_path), true);
                const auto right_corners = find_corner_candidates(calculate_border_turns(right_path), false);
                const auto left_types = classify_corners(left_path, left_corners);
                const auto right_types = classify_corners(right_path, right_corners);
                const auto trace = make_road_trace(
                    left_border, right_border, left_path, right_path, start, binary.cols, config);
                const auto cross = cross_tracker.update(
                    binary, start, left_path, right_path,
                    cross_entry_corner(left_path, left_corners, left_types),
                    cross_entry_corner(right_path, right_corners, right_types),
                    config, RingPhase::Normal, frame_number + 1, timestamp_ms, border_top_y);
                const auto guidance = select_guidance_path(
                    binary, start, trace, cross,
                    {left_border, left_path, left_corners, left_types},
                    {right_border, right_path, right_corners, right_types},
                    ground_H, ground_inverse, config, frame_number + 1, timestamp_ms, border_top_y);
                const auto& path = guidance.result;
                if (on_result) on_result(path);

                auto diagnostic = diagnose_elements(trace, start, config);
                diagnostic.frame = frame_number + 1;
                diagnostic.threshold_used = static_cast<int>(std::lround(threshold));
                if (diagnostic.candidate != 1) diagnostic.candidate = 0; // 本轮不运行环岛识别。
                debug_control.publish(diagnostic, path, config);
                // ponytail: 每秒一条必要日志，避免拐点抖动时逐帧输出堵住终端。
                if (!frame_number || timestamp_ms - last_log_ms >= 1000)
                {
                    last_log_ms = timestamp_ms;
                    const auto processing_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - started).count();
                    std::cout << "[vision] frame=" << diagnostic.frame
                            << " processing_us=" << processing_us
                            << " guide=" << guidance.reason
                            << " cross=" << cross_reason_name(cross.reason)
                            << " valid=" << path.valid
                            << " deviation_px=" << (path.valid ? path.deviation_x2 / 2.0 : 0) << '\n';
                }

                // 识别逐帧运行；图传显示本帧完整可靠边线和中线，前瞻仅作标记。
                if (frame_number % 4 == 0)
                {
                    if (debug_stream.has_clients())
                    {
                        cv::Mat overlay;
                        cv::cvtColor(upright, overlay, cv::COLOR_GRAY2BGR);
                        draw_guidance_path(overlay, left_border, right_border, trace, cross, guidance);
                        draw_detected_corners(overlay, left_path, left_corners, left_types, true);
                        draw_detected_corners(overlay, right_path, right_corners, right_types, false);
                        cv::putText(overlay, std::string("GUIDE ") + guidance.reason,
                            {5, 14}, cv::FONT_HERSHEY_SIMPLEX, 0.35,
                            path.valid ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255), 1);
                        cv::putText(overlay, std::string("CROSS ") + cross_reason_name(cross.reason),
                            {5, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(255, 255, 255), 1);
                        const std::string deviation = path.valid
                            ? cv::format("DEV %+.1f", path.deviation_x2 / 2.0) : "DEV INVALID";
                        cv::putText(overlay, deviation + " F" + std::to_string(diagnostic.frame),
                            {5, 235}, cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
                        if (!debug_stream.push_frame(overlay, 75))
                        {
                            std::cerr << "[vision] debug image push failed\n";
                            return false;
                        }
                    }
                    if (!raw_server.push_frame(upright, 80))
                    {
                        std::cerr << "[vision] HTTP frame push failed\n";
                        return false;
                    }
                }
                ++frame_number;
            }
            return true;
        }
        catch (const std::exception& error)
        {
            std::cerr << "[vision] error: " << error.what() << '\n';
            return false;
        }
    }
}
