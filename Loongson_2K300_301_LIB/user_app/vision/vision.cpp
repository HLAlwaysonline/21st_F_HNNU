#include "vision.hpp"
#include "vision_preview.hpp"
#include "vision_main_path.hpp"
#include "vision_main_bypass.hpp"
#include "vision_debug_server.hpp"
#include "vision_binary_capture.hpp"
#include "lq_camera_ex.hpp"
#include "lq_net_image_trans.hpp"
#include "lq_signal_handle.hpp"

#include <opencv2/imgproc.hpp>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <fcntl.h>

namespace vision
{

//========通过 HTTP 流式传输旋转后的灰度图像=========
bool stream_gray_http(void (*on_frame)(),
    const std::function<void(const VisionResult&)>& on_result,
    const std::function<cruise::MotorState()>& motor_read,
    const std::function<void(const cv::Mat&)>& binary_preview,
    const cruise::RingDriveCommand& ring_drive,const cruise::RingDriveCommand& board_drive)
    {
        try
        {
            lq_camera_ex camera(kCameraWidth, kCameraHeight, kCameraFps, LQ_CAMERA_0CPU_MJPG, board::kCameraDevice);
            if (!camera.is_cam_opened())
            {
                std::cerr << "[vision] camera open failed\n";
                return false;
            }
            std::cout << "[vision] requested=" << kCameraWidth << 'x' << kCameraHeight << '@' << kCameraFps
                << " driver_reported=" << camera.get_camera_width() << 'x' << camera.get_camera_height()
                << '@' << camera.get_camera_fps() << " stream_target_fps=" << kStreamFps << '\n';
            lq_http_image_server raw_server(8080), debug_stream(8081);
            DebugServer debug_control(ls_system_running, "", motor_read,ring_drive,board_drive);
            debug_control.publish_camera(0, kCameraFps, camera.get_camera_fps(), true);
            if (!raw_server.is_running() || !debug_stream.is_running() || !debug_control.start())
            {
                std::cerr << "[vision] debug services 8080/8081/8091 start failed\n";
                return false;
            }
            MainPathProcessor main_path;
            MainBypassProcessor main_bypass;
            RingDebugProcessor ring_debug;
            BoardLiveProcessor board_debug;
            unsigned board_revision=0;bool was_board_debug=false;
            unsigned ring_revision=0;
            bool was_ring_debug=false;
            DebugConfig previous_config = debug_control.config();
            std::uint64_t frame_number = 0, last_log_ms = 0, last_log_frame = 0;
            StreamCadence stream_cadence;

            // 显示与控制共用硬件入口中的地面标定；只初始化一次。
            std::vector<cv::Point2f> ground_corners;
            for (const auto& p : board::kGroundImageCorners)
                ground_corners.emplace_back(p[0], p[1]);
            const cv::Mat ground_H = make_ground_homography(ground_corners,
                board::kGroundWidthMm, board::kGroundLengthMm,
                cv::Size(kCameraWidth,kCameraHeight));
            cv::Mat ground_inverse;
            if (!ground_H.empty()) cv::invert(ground_H, ground_inverse);

            while (ls_system_running.load())
            {
                const auto request = debug_control.camera_status();
                if (request.state == 1)
                {
                    const bool stopped = !motor_read || motor_read().mode == cruise::MotorMode::Stopped;
                    const bool applied = stopped && camera.set_camera_fps(request.requested);
                    debug_control.publish_camera(request.sequence, request.requested,
                                                 camera.get_camera_fps(), applied);
                    if (!camera.is_cam_opened())
                    {
                        std::cerr << "[vision] camera stream restart failed\n";
                        return false;
                    }
                    main_path.reset();
                }
                cv::Mat gray = camera.get_frame_gray();
                if (gray.empty()) continue;
                if (gray.size() != cv::Size(kCameraWidth,kCameraHeight) || gray.type() != CV_8UC1)
                {
                    std::cerr << "[vision] unexpected frame format\n";
                    return false;
                }
                const auto started = std::chrono::steady_clock::now();
                const auto timestamp_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        started.time_since_epoch()).count());
                const auto timestamp_ms = timestamp_ns / 1000000;
                cv::Mat upright;
                cv::rotate(gray, upright, cv::ROTATE_180);
                if (on_frame) on_frame();

                const auto ring_request=debug_control.ring_request();
                const auto board_request=debug_control.board_request();
                if(board_request.active!=was_board_debug || (board_request.active && board_request.revision!=board_revision)) {
                    board_debug.reset();main_path.reset();ring_debug.reset();main_bypass.reset();
                    board_revision=board_request.revision;was_board_debug=board_request.active;
                }
                const DebugConfig config = board_request.active?board_request.config:ring_request.active?ring_request.config:debug_control.config();
                if(ring_request.active!=was_ring_debug ||
                    (ring_request.active && ring_revision!=ring_request.revision))
                {
                    ring_debug.reset();main_path.reset();main_bypass.reset();
                    ring_revision=ring_request.revision;was_ring_debug=ring_request.active;
                }
                if (config.threshold != previous_config.threshold ||
                    config.auto_threshold != previous_config.auto_threshold ||
                    config.bottom_skip != previous_config.bottom_skip ||
                    config.min_width != previous_config.min_width ||
                    config.lookahead != previous_config.lookahead || config.max_shift != previous_config.max_shift)
                {
                    main_path.reset();
                    main_bypass.reset(); // 裁切/处理参数改变后，不能沿用旧下沿投影和停车预览。
                }
                previous_config = config;

                cv::Mat binary;
                const auto roi = processing_roi(upright.size(), config);
                const double threshold = threshold_frame(upright, config, binary);
                if (binary_preview) binary_preview(binary); // 只读显示；不改变识别输入/结果。
                if(board_request.active)
                {
                    const auto result=board_debug.update(binary,config,board_request.tuning,ground_H,
                        ground_inverse,frame_number+1,timestamp_ms,roi.y,motor_read?motor_read():cruise::MotorState{},board_request.capture_requested);
                    if(on_result)on_result(debug_control.board_path(result,board_request.revision));
                    if(stream_cadence.due(timestamp_ns)) {
                        debug_control.publish_board(result,board_request.revision);
                        if(!raw_server.push_binary(binary))return false;
                        if(debug_stream.has_clients()) {
                            cv::Mat overlay;cv::cvtColor(binary,overlay,cv::COLOR_GRAY2BGR);
                            draw_board_live(overlay,result,board_request.tuning);
                            draw_birdseye_inset(overlay,upright,ground_H,roi);
                            if(!debug_stream.push_frame(overlay,75))return false;
                        }
                    }
                    ++frame_number;continue; // 独立绕障支路不执行普通、十字或环岛处理。
                }
                if(ring_request.active)
                {
                    const auto result=ring_debug.update(binary,config,ring_request.tuning,ground_H,
                        ground_inverse,frame_number+1,timestamp_ms,roi.y);
                    // 同一板端每帧结果供环岛独立低速巡航；运行层核验来源/启停所有权。
                    if(on_result)on_result(debug_control.ring_path(result,ring_request.revision));
                    if(stream_cadence.due(timestamp_ns))
                    {
                        debug_control.publish_ring(result,ring_request.revision);
                        if(!raw_server.push_binary(binary))return false;
                        if(debug_stream.has_clients())
                        {
                            cv::Mat overlay;cv::cvtColor(binary,overlay,cv::COLOR_GRAY2BGR);
                            draw_ring_debug(overlay,result);
                            draw_birdseye_inset(overlay,upright,ground_H,roi);
                            if(!debug_stream.push_frame(overlay,75))return false;
                        }
                        if(!raw_server.push_frame(upright,80))return false;
                    }
                    ++frame_number;
                    continue; // 普通/十字的扫线、角点、中线、自适应前瞻和预测均不再执行。
                }
                const int border_top_y = roi.y;
                const auto main_bypass_config=debug_control.main_bypass_config();
                const auto result=main_path.update(binary,config,ground_H,ground_inverse,
                    frame_number+1,timestamp_ms,border_top_y,ring_request.tuning,main_bypass.busy(),main_bypass_config.enabled);
                const auto bypass=main_bypass.update(binary,config,result,ground_H,ground_inverse,
                    main_bypass_config,motor_read?motor_read():cruise::MotorState{},frame_number+1,timestamp_ms);
                debug_control.publish_main_bypass(bypass);
                const auto& start=result.start;
                const auto& cross=result.cross;
                const auto& guidance=result.ring.guidance;
                DebugConfig selected = config;
                if (guidance.result.target_y >= border_top_y && guidance.result.target_y <= start.y)
                    selected.lookahead = start.y - guidance.result.target_y;
                const auto& path = bypass.path;
                if (on_result) on_result(path);

                auto diagnostic = diagnose_elements(result.trace, start, selected);
                diagnostic.frame = frame_number + 1;
                diagnostic.threshold_used = static_cast<int>(std::lround(threshold));
                if (diagnostic.candidate != 1) diagnostic.candidate = 0;
                debug_control.publish(diagnostic, path, config);
                // ponytail: 每秒一条必要日志，避免拐点抖动时逐帧输出堵住终端。
                if (!frame_number || timestamp_ms - last_log_ms >= 1000)
                {
                    const double processing_fps = last_log_ms ?
                        (diagnostic.frame-last_log_frame)*1000.0/(timestamp_ms-last_log_ms) : 0.0;
                    last_log_ms = timestamp_ms;
                    last_log_frame = diagnostic.frame;
                    const auto processing_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - started).count();
                    std::cout << "[vision] frame=" << diagnostic.frame
                            << " processing_fps=" << processing_fps
                            << " processing_us=" << processing_us
                            << " guide=" << guidance.reason
                            << " cross=" << cross_reason_name(cross.reason)
                            << " cross_phase=" << cross_phase_name(cross.phase)
                            << " ring_stage=" << static_cast<unsigned>(result.ring.ring.status.stage)
                            << " base_candidate=" << result.board.reason << " base_id=" << result.board.id
                            << " valid=" << path.valid
                            << " deviation_px=" << (path.valid ? path.deviation_x2 / 2.0 : 0) << '\n';
                }

                // 识别逐帧运行；图传显示本帧完整可靠边线和中线，前瞻仅作标记。
                if (stream_cadence.due(timestamp_ns))
                {
                    // 同一帧threshold_frame的原始二值输入，接口等待时才复制，不画线。
                    if (!raw_server.push_binary(binary)) return false;
                    if (debug_stream.has_clients())
                    {
                        cv::Mat overlay;
                        cv::cvtColor(binary, overlay, cv::COLOR_GRAY2BGR);
                        draw_guidance_path(overlay, result.left, result.right, result.trace, cross, guidance);
                        if(result.ring.active())draw_ring_guidance(overlay,result.ring);
                        draw_detected_corners(overlay, result.left_path, result.left_corners, result.left_types, true);
                        draw_detected_corners(overlay, result.right_path, result.right_corners, result.right_types, false);
                        draw_board_track(overlay,result.board,border_top_y);
                        draw_main_bypass(overlay,bypass,roi.y,roi.y+roi.height-1);
                        auto cropped_overlay = overlay(roi);
                        cv::putText(cropped_overlay, std::string("GUIDE ") +
                            (!bypass.approach_line.empty() || bypass.stage!=MainBypassStage::Watching?bypass.reason:guidance.reason),
                            {3, 8}, cv::FONT_HERSHEY_SIMPLEX, 0.25,
                            path.valid && path.source != PathSource::TrendPrediction ?
                                cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255), 1);
                        const std::string element = result.ring.active()?
                            "RING "+std::to_string(static_cast<unsigned>(result.ring.ring.status.stage))+"/"+result.ring.selection_reason:
                            std::string("CROSS ")+cross_phase_name(cross.phase)+"/"+cross_reason_name(cross.reason);
                        cv::putText(cropped_overlay, element,
                            {3, 17}, cv::FONT_HERSHEY_SIMPLEX, 0.25, cv::Scalar(255, 255, 255), 1);
                        if(bypass.stage!=MainBypassStage::Watching)
                            cv::putText(cropped_overlay,"LEFT P"+std::to_string(bypass.target)+"/"+bypass.reason,
                                {3,26},cv::FONT_HERSHEY_SIMPLEX,.25,cv::Scalar(0,255,255),1);
                        const std::string deviation = path.valid
                            ? cv::format(path.target_found ? "DEV %+.1f" : "TURN %+.1f",
                                path.deviation_x2 / 2.0) : "DEV INVALID";
                        cv::putText(cropped_overlay, deviation + " F" + std::to_string(diagnostic.frame),
                            {3, cropped_overlay.rows-3},
                            cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(255, 255, 255), 1);
                        draw_birdseye_inset(cropped_overlay,upright,ground_H,roi);
                        if (!debug_stream.push_frame(cropped_overlay, 75))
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

bool export_binary(unsigned frame_count)
{
    if (!frame_count || isatty(STDOUT_FILENO))
    {
        std::cerr << "[binary] 请从电脑capture_binary.py运行，不向终端输出二值字节。\n";
        return false;
    }
    // SDK和信号日志也写stdout；先隔离日志，数据只写保留的FD。
    const int data_fd = dup(STDOUT_FILENO);
    if (data_fd < 0) return false;
    struct CloseFd { int fd; ~CloseFd() { close(fd); } } close_fd{data_fd};
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return false;
    const int flags = fcntl(data_fd, F_GETFL);
    if (flags < 0 || fcntl(data_fd, F_SETFL, flags | O_NONBLOCK) < 0) return false;
    signal(SIGPIPE, SIG_IGN); // SSH断开返回写失败，不再继续采集。
    try
    {
        // 只读加载已保存参数；绝不start()，不监听8091，也不保存板端文件。
        DebugServer settings(ls_system_running);
        const auto config = settings.config();
        lq_camera_ex camera(kCameraWidth, kCameraHeight, kCameraFps, LQ_CAMERA_0CPU_MJPG, board::kCameraDevice);
        if (!camera.is_cam_opened())
        {
            std::cerr << "[binary] camera open failed\n";
            return false;
        }
        const double reported_fps = camera.get_camera_fps();
        const int actual_fps = std::isfinite(reported_fps) && reported_fps > 0 && reported_fps <= 1000 ?
            static_cast<int>(std::lround(reported_fps * 1000)) : 0;
        const std::string header = "BINARY_CAPTURE 1 " + std::to_string(kCameraWidth) + " " +
            std::to_string(kCameraHeight) + " " + std::to_string(kCameraWidth * kCameraHeight) + " " + std::to_string(frame_count) +
            " " + std::to_string(kCameraFps) + " " + std::to_string(actual_fps) + "\nCONFIG " +
            std::to_string(config.threshold) + " " + std::to_string(int(config.auto_threshold)) + " " +
            std::to_string(config.bottom_skip) + " " + std::to_string(config.min_width) + " " +
            std::to_string(config.max_shift) + " " + std::to_string(config.lookahead) + " " +
            std::to_string(config.cross_expand) + " " + std::to_string(config.ring_expand) + " " +
            std::to_string(config.stable_limit) + "\n";
        if (!write_capture_bytes(data_fd, header.data(), header.size())) return false;
        std::cerr << "[binary] 只读采集，不启动电机/遥控/HTTP；目标帧数=" << frame_count
                  << " 请求FPS=" << kCameraFps << " 驱动回读FPS=" << actual_fps / 1000.0
                  << "；请手动推车记录十字多角度。\n"
                  << "[binary] 阈值=" << config.threshold << " 自动=" << config.auto_threshold
                  << "；仅加载已保存参数，不沿用其他进程未保存的表单。\n";
        unsigned frames = 0;
        auto last_frame = std::chrono::steady_clock::now();
        while (ls_system_running.load() && frames < frame_count)
        {
            const auto gray = camera.get_frame_gray();
            const auto now = std::chrono::steady_clock::now();
            if (gray.empty())
            {
                if (now - last_frame < std::chrono::seconds(5))
                {
                    usleep(10000); // 设备异常立即返回时也不忙等占满CPU。
                    continue;
                }
                std::cerr << "[binary] 5秒未取得图像，采集失败\n";
                return false;
            }
            if (gray.size() != cv::Size(kCameraWidth, kCameraHeight) || gray.type() != CV_8UC1)
            {
                std::cerr << "[binary] unexpected frame format\n";
                return false;
            }
            last_frame = now;
            const auto timestamp_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
            cv::Mat upright, binary;
            cv::rotate(gray, upright, cv::ROTATE_180);
            const int used = static_cast<int>(std::lround(threshold_frame(upright, config, binary)));
            // 不调用扫线或绘图：这里正是正式视觉的输入二值，不经过JPEG重编码。
            if (!write_capture_frame(data_fd, binary, frames + 1, timestamp_ns, used))
            {
                std::cerr << "[binary] 发送失败或超过2秒，已停止采集\n";
                return false;
            }
            ++frames;
        }
        const std::string end = "END " + std::to_string(frames) + "\n";
        return write_capture_bytes(data_fd, end.data(), end.size()) && frames == frame_count;
    }
    catch (const std::exception& error)
    {
        std::cerr << "[binary] " << error.what() << '\n';
        return false;
    }
}
}
