#ifndef USER_APP_VISION_PREVIEW_HPP
#define USER_APP_VISION_PREVIEW_HPP

#include <opencv2/core.hpp>

namespace vision
{
// 仅修改显示叠加图；原图坐标的灰度和地面H保持只读。
// 右上角保持主图比例，面积约1/8；无有效映射时不绘制。
void draw_birdseye_inset(cv::Mat& overlay, const cv::Mat& upright_gray,
                        const cv::Mat& image_to_ground, const cv::Rect& processing_roi);
}
#endif
