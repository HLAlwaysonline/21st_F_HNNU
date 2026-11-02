// 真实摄像头类 + 模拟V4L2调用；不打开设备，不产生电机输出。
#include "lq_camera_ex.hpp"
#include <linux/videodev2.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdarg>
#include <cmath>
#include <cstring>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

namespace {
constexpr int camera_fd = 99;
std::array<std::array<unsigned char, 38400>, 3> buffers{};
unsigned numerator = 1, denominator = 90;
bool streaming = false, fail_set = false, fail_read = false, fail_queue = false;
int queued = 0, stopped = 0;
bool overwrite_on_queue = false;
int wait_result = 1;
unsigned frame_bytes = 38400;
}
extern "C" {
int __real_open(const char*, int, ...);
int __wrap_open(const char* path, int flags, ...)
{
    if (!std::strcmp(path, "/fake-camera")) return camera_fd;
    if (flags & O_CREAT) {
        va_list args; va_start(args, flags); int mode = va_arg(args, int); va_end(args);
        return __real_open(path, flags, mode);
    }
    return __real_open(path, flags);
}
int __real_close(int);
int __wrap_close(int fd) { return fd == camera_fd ? 0 : __real_close(fd); }
void* __real_mmap(void*, size_t, int, int, int, off_t);
void* __wrap_mmap(void* addr, size_t size, int prot, int flags, int fd, off_t offset)
{
    return fd == camera_fd ? buffers.at(offset).data() : __real_mmap(addr, size, prot, flags, fd, offset);
}
int __real_munmap(void*, size_t);
int __wrap_munmap(void* addr, size_t size)
{
    for (auto& buffer : buffers) if (addr == buffer.data()) return 0;
    return __real_munmap(addr, size);
}
int __real_ioctl(int, unsigned long, ...);
int __real_select(int, fd_set*, fd_set*, fd_set*, timeval*);
int __wrap_select(int count, fd_set* read, fd_set* write, fd_set* error, timeval* timeout)
{
    return count == camera_fd + 1 ? wait_result : __real_select(count, read, write, error, timeout);
}
int __wrap_ioctl(int fd, unsigned long request, ...)
{
    va_list args; va_start(args, request); void* data = va_arg(args, void*); va_end(args);
    if (fd != camera_fd) return __real_ioctl(fd, request, data);
    switch (request) {
    case VIDIOC_S_FMT: return 0;
    case VIDIOC_G_FMT: {
        auto& fmt = *static_cast<v4l2_format*>(data);
        fmt.fmt.pix.width = 160; fmt.fmt.pix.height = 120;
        return 0;
    }
    case VIDIOC_S_PARM: {
        assert(!streaming); // 不在采集中从其它线程直接改驱动。
        if (fail_set) return -1;
        const auto fps = static_cast<v4l2_streamparm*>(data)->parm.capture.timeperframe.denominator;
        numerator = fps == 60 ? 1001 : 1;
        denominator = fps == 60 ? 30000 : fps; // 驱动协商值可以不同于请求值。
        return 0;
    }
    case VIDIOC_G_PARM: {
        if (fail_read) return -1;
        auto& interval = static_cast<v4l2_streamparm*>(data)->parm.capture.timeperframe;
        interval.numerator = numerator; interval.denominator = denominator;
        return 0;
    }
    case VIDIOC_REQBUFS: queued = 0; return 0;
    case VIDIOC_QUERYBUF: {
        auto& buffer = *static_cast<v4l2_buffer*>(data);
        buffer.length = 38400; buffer.m.offset = buffer.index;
        return 0;
    }
    case VIDIOC_QBUF:
        if (fail_queue) return -1;
        if (overwrite_on_queue) buffers.at(static_cast<v4l2_buffer*>(data)->index).fill(238);
        ++queued; return 0;
    case VIDIOC_DQBUF: {
        assert(streaming && queued > 0);
        --queued;
        auto& buffer = *static_cast<v4l2_buffer*>(data);
        buffer.index = 0; buffer.bytesused = frame_bytes;
        return 0;
    }
    case VIDIOC_STREAMON:
        if (queued != 3) return -1;
        streaming = true; return 0;
    case VIDIOC_STREAMOFF:
        streaming = false; queued = 0; ++stopped; return 0;
    default: assert(false); return -1;
    }
}
}
int main()
{
    lq_camera_ex camera(160, 120, 90, LQ_CAMERA_0CPU_MJPG, "/fake-camera");
    assert(camera.is_cam_opened() && streaming);
    cv::Mat packed(120, 160, CV_8UC2, buffers[0].data());
    for (int y = 0; y < packed.rows; ++y)
        for (int x = 0; x < packed.cols; ++x)
            packed.at<cv::Vec2b>(y, x) = {static_cast<unsigned char>((x + y) % 256),
                static_cast<unsigned char>(x % 2 ? 180 : 70)};
    const cv::Mat original = packed.clone();
    cv::Mat expected_y; cv::extractChannel(original, expected_y, 0);
    overwrite_on_queue = true;
    const auto gray = camera.get_frame_gray();
    assert(gray.type() == CV_8UC1 && gray.size() == expected_y.size());
    assert(cv::norm(gray, expected_y, cv::NORM_INF) == 0 && buffers[0][0] == 238);
    overwrite_on_queue = false;
    original.copyTo(packed);
    cv::Mat expected_color; cv::cvtColor(original, expected_color, cv::COLOR_YUV2BGR_YUYV);
    assert(cv::norm(camera.get_frame_raw(), expected_color, cv::NORM_INF) == 0);
    cv::Mat raw, joint_gray, expected_gray;
    cv::cvtColor(expected_color, expected_gray, cv::COLOR_BGR2GRAY);
    assert(camera.get_frame_raw_gray(raw, joint_gray));
    assert(cv::norm(raw, expected_color, cv::NORM_INF) == 0);
    assert(cv::norm(joint_gray, expected_gray, cv::NORM_INF) == 0);
    wait_result = 0; assert(camera.get_frame_gray().empty() && queued == 3); wait_result = 1;
    assert(!camera.set_camera_fps(0) && stopped == 0);
    assert(camera.set_camera_fps(60));
    assert(streaming && queued == 3 && stopped == 1);
    assert(std::abs(camera.get_camera_fps() - 30000.0 / 1001) < 0.000001);
    fail_set = true;
    assert(!camera.set_camera_fps(120) && streaming && queued == 3);
    assert(std::abs(camera.get_camera_fps() - 30000.0 / 1001) < 0.000001);
    fail_set = false; fail_read = true;
    assert(!camera.set_camera_fps(90) && camera.get_camera_fps() == 0 && streaming);
    fail_read = false;
    assert(camera.set_camera_fps(90) && camera.get_camera_fps() == 90);
    fail_queue = true;
    assert(!camera.set_camera_fps(60) && !streaming && !camera.is_cam_opened());
    assert(camera.get_frame_gray().empty());
    fail_queue = false;
    {
        lq_camera_ex jpeg_camera(160, 120, 90, LQ_CAMERA_HIGH_MJPG, "/fake-camera");
        std::vector<unsigned char> encoded;
        assert(cv::imencode(".jpg", expected_color, encoded) && encoded.size() < buffers[0].size());
        std::copy(encoded.begin(), encoded.end(), buffers[0].begin());
        frame_bytes = encoded.size();
        const auto jpeg_gray = jpeg_camera.get_frame_gray();
        assert(jpeg_gray.type() == CV_8UC1);
        assert(cv::norm(jpeg_gray, cv::imdecode(encoded, cv::IMREAD_GRAYSCALE), cv::NORM_INF) == 0);
    }
    std::cout << "PASS: direct Y, buffer ownership, color compatibility, MJPEG gray, timeout, FPS and failures\n";
}
