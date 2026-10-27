#include "vision_binary_capture.hpp"

#include <opencv2/imgproc.hpp>
#include <poll.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstdio>

namespace vision
{
namespace
{
using Clock = std::chrono::steady_clock;
bool write_until(int fd, const void* bytes, std::size_t size, Clock::time_point deadline)
{
    const auto* data = static_cast<const char*>(bytes);
    while (size)
    {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - Clock::now()).count();
        if (remaining <= 0) return false;
        pollfd event{fd, POLLOUT, 0};
        const int ready = poll(&event, 1, static_cast<int>(remaining));
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0 || !(event.revents & POLLOUT)) return false;
        const auto written = write(fd, data, size);
        if (written < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (written <= 0) return false;
        data += written;
        size -= static_cast<std::size_t>(written);
    }
    return true;
}
}

cv::Rect processing_roi(cv::Size size, const DebugConfig& config)
{
    if (!supported_image_size(size) || !valid_debug_config(config,size.height)) return {};
    const int top=image_y(kScanTopY,size.height); // 沿用原扫线顶部，160×120时为第25行。
    const int end=size.height-config.bottom_skip;
    return end>top ? cv::Rect(0,top,size.width,end-top) : cv::Rect{};
}

double threshold_frame(const cv::Mat& upright, const DebugConfig& config, cv::Mat& binary)
{
    const auto roi=processing_roi(upright.size(),config);
    CV_Assert(upright.type()==CV_8UC1 && !roi.empty());
    binary.create(upright.size(),CV_8UC1);
    auto cropped=binary(roi);
    const double used=cv::threshold(upright(roi), cropped, config.auto_threshold ? 0.0 : config.threshold,
        255, cv::THRESH_BINARY | (config.auto_threshold ? cv::THRESH_OTSU : 0));
    // ponytail: 仅保留小幅坐标画布以复用标定/控制；区外不读取灰度、不参与Otsu或扫线。
    binary.rowRange(0,roi.y).setTo(kRoadBlack);
    if (roi.br().y<binary.rows) binary.rowRange(roi.br().y,binary.rows).setTo(kRoadBlack);
    return used;
}

bool write_capture_bytes(int fd, const void* data, std::size_t size)
{
    return write_until(fd, data, size, Clock::now() + std::chrono::seconds(2));
}

bool write_capture_frame(int fd, const cv::Mat& binary, std::uint64_t frame,
                         std::uint64_t timestamp_ns, int threshold_used)
{
    if (binary.size() != cv::Size(kCameraWidth, kCameraHeight) || binary.type() != CV_8UC1 ||
        !frame || !timestamp_ns || threshold_used < 0 || threshold_used > 255) return false;
    char header[96];
    const int length = std::snprintf(header, sizeof(header), "FRAME %llu %llu %d\n",
        static_cast<unsigned long long>(frame), static_cast<unsigned long long>(timestamp_ns), threshold_used);
    if (length <= 0 || length >= static_cast<int>(sizeof(header))) return false;
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    if (!write_until(fd, header, static_cast<std::size_t>(length), deadline)) return false;
    if (binary.isContinuous())
        return write_until(fd, binary.data, binary.total(), deadline);
    for (int y = 0; y < binary.rows; ++y)
        if (!write_until(fd, binary.ptr(y), binary.cols, deadline)) return false;
    return true;
}
}
