#include "vision.hpp"

namespace vision
{
    
    int road_pixel_at(
            const cv::Mat& binary,
            int x,
            int y,
            const cv::Mat& valid_mask
        )
        {
            // 必须是非空的、单通道8位图像。
            if (binary.empty() || binary.type() != CV_8UC1)
            {
                return kRoadInvalid;
            }

            // 先检查坐标，再访问像素，避免越界。
            if (x < 0 || x >= binary.cols ||
                y < 0 || y >= binary.rows)
            {
                return kRoadInvalid;
            }

            // 当前可以不传掩膜；以后用于标记映射无效区域。
            if (!valid_mask.empty())
            {
                if (valid_mask.type() != CV_8UC1 ||
                    valid_mask.size() != binary.size())
                {
                    return kRoadInvalid;
                }

                if (valid_mask.at<unsigned char>(y, x) == 0)
                {
                    return kRoadInvalid;
                }
            }

            // OpenCV 访问像素的顺序是：行y、列x。
            const int value = binary.at<unsigned char>(y, x);

            // 严格接收二值图的黑、白两种像素。
            if (value == kRoadBlack || value == kRoadWhite)
            {
                return value;
            }

            return kRoadInvalid;
        }
}