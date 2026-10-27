#ifndef USER_APP_VISION_BINARY_CAPTURE_HPP
#define USER_APP_VISION_BINARY_CAPTURE_HPP

#include "vision.hpp"

namespace vision
{
// 正式160×120图只处理原图y=25至起扫行（含）；320参考图按比例换算顶部。
cv::Rect processing_roi(cv::Size image_size, const DebugConfig& config);
// 只在裁切区内统计和二值化；输出保留原图坐标，区外清黑占位且不扫，避免重标定/改协议。
double threshold_frame(const cv::Mat& upright, const DebugConfig& config, cv::Mat& binary);

// fd由调用者设为非阻塞；一次记录共用2秒发送期限，失败后不得续写下一帧。
bool write_capture_bytes(int fd, const void* data, std::size_t size);
bool write_capture_frame(int fd, const cv::Mat& binary, std::uint64_t frame,
                         std::uint64_t timestamp_ns, int threshold_used);

// 显式只读采集模式：只经stdout发送，不落盘、不初始化电机或网络服务。
bool export_binary(unsigned frame_count);
}
#endif
