#include "vision.hpp"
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




//========捕获图像(扫线版)并保存为 vision_gray.png 和 vision_binary.png=========
RoadTrace trace_white_road(
    const cv::Mat& binary,
    const StartLine& start,
    int min_width,
    int max_shift
    )
    {
        RoadTrace trace;
        
       if (binary.empty() ||
            binary.type() != CV_8UC1 ||
            min_width <= 0 ||
            max_shift < 0)
            {
                return trace;
            }

            if (!start.valid)
            {
                trace.stop_reason = TraceStopReason::NoStart;
                return trace;
            }

            if (start.y < 0 || start.y >= binary.rows ||
                start.left_x < 0 || start.left_x >= binary.cols ||
                start.right_x < 0 || start.right_x >= binary.cols ||
                start.left_x > start.right_x)
            {
                return trace;
            }

        trace.left.emplace_back(start.left_x, start.y);
        trace.right.emplace_back(start.right_x, start.y);
        trace.center.emplace_back
            (
                (start.left_x + start.right_x) / 2,
                start.y
            );

        trace.stop_reason = TraceStopReason::ReachedTop;//
        trace.stop_y = 0;// 如果后面没有提前停下，就认为扫线成功到达图像顶部。
        
        double previous_center =
            (start.left_x + start.right_x) / 2.0;

        for (int y = start.y - 1; y >= 0; --y)
        {
            int best_left = -1;
            int best_right = -1;
            double best_distance = binary.cols + 1.0;

            for (int x = 0; x < binary.cols;)
            {
                if (binary.at<unsigned char>(y, x) == 0)
                {
                    ++x;
                    continue;
                }

                const int left = x;

                while (x < binary.cols &&
                    binary.at<unsigned char>(y, x) != 0)
                {
                    ++x;
                }

                const int right = x - 1;
                const int width = right - left + 1;

                if (width < min_width)
                {
                    continue;
                }

                const double center = (left + right) / 2.0;
                const double distance =
                    std::abs(center - previous_center);

                if (distance < best_distance)
                {
                    best_left = left;
                    best_right = right;
                    best_distance = distance;
                }
            }

            if (best_left < 0)//这一行没有找到宽度达标的白色区域。best_left 初始值是 -1；只有找到合格白段，才会被改成它的左边界坐标。因此这里把停止原因记成“没找到白段”，并记录发生在哪一行
                {
                    trace.stop_reason = TraceStopReason::NoWhiteSegment;
                    trace.stop_y = y;
                    break;
                }

                if (best_distance > max_shift)//找到了白段，但它的中心相对上一行跳得太远。继续跟踪可能会跳到背景的另一块白色区域，所以记录为“中心跳变过大”并停止
                {
                    trace.stop_reason = TraceStopReason::CenterJumpExceeded;
                    trace.stop_y = y;
                    break;
                }//
 
            trace.left.emplace_back(best_left, y);
            trace.right.emplace_back(best_right, y);
            trace.center.emplace_back
            (
                (best_left + best_right) / 2,
                y
            );
            previous_center =(best_left + best_right) / 2.0;
        }

        return trace;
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
                320, 240, 120,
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
                cv::Mat binary;
                const double used_threshold = cv::threshold(    
                    upright, binary, config.auto_threshold ? 0.0 : config.threshold,
                    255, cv::THRESH_BINARY |
                    (config.auto_threshold ? cv::THRESH_OTSU : 0));
                    // 只在第一帧验证像素读取接口。
                    if (frame_number == 0)
                    {
                        std::cout
                            << "[vision] pixel access:"
                            << " left_out=" << road_pixel_at(binary, -1, 0)
                            << " right_out=" << road_pixel_at(binary, binary.cols, 0)
                            << " inside=" << road_pixel_at(binary, 0, 0)
                            << std::endl;
                    }
                const StartLine start = find_start_line(binary, config.bottom_skip, config.min_width);
                BorderTrace left_border;
                BorderTrace right_border;
                    if (start.valid)
                    {
                        left_border = trace_border(
                            binary,
                            cv::Point(start.left_x, start.y),
                            true);

                        right_border = trace_border(
                            binary,
                            cv::Point(start.right_x, start.y),
                            false);
                    }

                const RoadTrace trace = trace_white_road(
                    binary, start, config.min_width, config.max_shift);
                    // 20像素是初始诊断警戒值，后面根据实际图像调整。
                const TraceQuality quality = analyze_trace_quality(
                    trace, binary.cols, 20);// 20像素是初始诊断警戒值，后面根据实际图像调整。
                ElementDiagnostic diagnostic = diagnose_elements(trace, start, config);
                diagnostic.frame = frame_number + 1;
                diagnostic.threshold_used = static_cast<int>(std::lround(used_threshold));
                const VisionResult path = make_vision_result(
                    trace, start, config.lookahead, binary.cols,
                    diagnostic.frame, timestamp_ms);

                debug_control.publish(diagnostic, path, config);
                // 扫线逐帧计算，叠加图只在需要图传的帧上绘制。
                if (frame_number % 4 == 0)
                {
                    cv::Mat overlay;
                    cv::cvtColor(upright, overlay, cv::COLOR_GRAY2BGR);
                    const int target_y = start.y - config.lookahead;
                    if (start.y >= 0)
                        cv::line(overlay, cv::Point(0, start.y),
                                 cv::Point(binary.cols - 1, start.y),
                                 cv::Scalar(255, 0, 0), 1);
                    if (target_y >= 0)
                        cv::line(overlay, cv::Point(0, target_y),
                                 cv::Point(binary.cols - 1, target_y),
                                 cv::Scalar(0, 0, 255), 1);
                    if (start.valid)
                    {
                        cv::circle(overlay, cv::Point(start.left_x, start.y),
                                   3, cv::Scalar(0, 0, 255), -1);
                        cv::circle(overlay, cv::Point(start.right_x, start.y),
                                   3, cv::Scalar(0, 255, 255), -1);
                    }
                    for (std::size_t i = 1; i < trace.center.size(); ++i)
                    {
                        cv::line(overlay, trace.left[i - 1], trace.left[i],
                                 cv::Scalar(0, 0, 255), 1);
                        cv::line(overlay, trace.right[i - 1], trace.right[i],
                                 cv::Scalar(0, 255, 255), 1);
                        cv::line(overlay, trace.center[i - 1], trace.center[i],
                                 cv::Scalar(0, 255, 0), 1);
                    }

                    // 新左边界：紫色。
                    if (left_border.points.size() > 1)
                    {
                        cv::polylines(
                            overlay, left_border.points, false,
                            cv::Scalar(255, 0, 255), 1);
                    }

                    // 新右边界：青色。
                    if (right_border.points.size() > 1)
                    {
                        cv::polylines(
                            overlay, right_border.points, false,
                            cv::Scalar(255, 255, 0), 1);
                    }
                    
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

                    if (frame_number == 0)
                    {
                        // 构造一张直道：第3～8列为白色。
                        cv::Mat sample(8, 12, CV_8UC1, cv::Scalar(0));
                        sample.colRange(3, 9).setTo(255);

                        const auto test_left =
                            trace_border(sample, cv::Point(3, 6), true);

                        const auto test_right =
                            trace_border(sample, cv::Point(8, 6), false);

                        if (test_left.points.size() != 7 ||
                            test_right.points.size() != 7 ||
                            test_left.stop_reason != BorderStopReason::ReachedTop ||
                            test_right.stop_reason != BorderStopReason::ReachedTop)
                        {
                            std::cerr << "[vision] border self-check failed\n";
                            return false;
                        }

                        std::cout
                            << "[vision] border self-check passed"
                            << "\n[vision] border:"
                            << " L_points=" << left_border.points.size()
                            << " L_invalid=" << left_border.invalid_samples
                            << " L_stop=" << static_cast<int>(left_border.stop_reason)
                            << " R_points=" << right_border.points.size()
                            << " R_invalid=" << right_border.invalid_samples
                            << " R_stop=" << static_cast<int>(right_border.stop_reason)
                            << '\n';
    }
                    // 紫线标出扫线停止的行
                    if ((trace.stop_reason == TraceStopReason::NoWhiteSegment ||
                        trace.stop_reason == TraceStopReason::CenterJumpExceeded) &&
                        trace.stop_y >= 0)
                        {
                            cv::line
                            (
                                overlay,
                                cv::Point(0, trace.stop_y),
                                cv::Point(binary.cols - 1, trace.stop_y),
                                cv::Scalar(255, 0, 255),
                                1
                            );
                        }


                    if (diagnostic.target_left >= 0)
                    {
                        cv::circle(overlay,
                            cv::Point(diagnostic.target_left, diagnostic.target_y),
                            4, cv::Scalar(255, 0, 255), -1);
                        cv::circle(overlay,
                            cv::Point(diagnostic.target_right, diagnostic.target_y),
                            4, cv::Scalar(255, 0, 255), -1);
                    }
                    if (path.valid)
                        cv::circle(overlay,
                            cv::Point(path.center_x2 / 2, path.target_y),
                            4, cv::Scalar(255, 0, 255), -1);
                    static const char* names[] = {"NORMAL", "CROSS?", "LEFT RING?",
                                                   "RIGHT RING?", "NO TARGET"};
                    cv::putText(overlay, names[diagnostic.candidate],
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

                            if (path.target_found)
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
                                cv::Scalar(0, 0, 255), -1);
                            cv::circle(start_debug,
                                cv::Point(start.right_x, start.y), 4,
                                cv::Scalar(0, 255, 255), -1);
                        }
                        cv::Mat trace_debug = start_debug.clone();
                        for (std::size_t i = 1; i < trace.center.size(); ++i)
                        {
                            cv::line(trace_debug, trace.left[i - 1], trace.left[i],
                                     cv::Scalar(0, 0, 255), 1);
                            cv::line(trace_debug, trace.right[i - 1], trace.right[i],
                                     cv::Scalar(0, 255, 255), 1);
                            cv::line(trace_debug, trace.center[i - 1], trace.center[i],
                                     cv::Scalar(0, 255, 0), 1);
                        }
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
