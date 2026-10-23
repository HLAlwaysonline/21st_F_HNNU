// 真实摄像头类 + 模拟V4L2调用；不打开设备，不产生电机输出。
#include "lq_camera_ex.hpp"
#include <linux/videodev2.h>
#include <sys/mman.h>
#include <array>
#include <cassert>
#include <cstdarg>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
constexpr int camera_fd = 9999;
std::array<std::array<unsigned char, 38400>, 3> buffers{};
unsigned numerator = 1, denominator = 90;
bool streaming = false, fail_set = false, fail_read = false, fail_queue = false;
int queued = 0, stopped = 0;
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
        ++queued; return 0;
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
    std::cout << "PASS: driver negotiation, fractional FPS, STREAMOFF/QBUF/STREAMON and failures\n";
}
