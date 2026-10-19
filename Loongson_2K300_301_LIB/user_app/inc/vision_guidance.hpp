#ifndef USER_APP_VISION_GUIDANCE_HPP
#define USER_APP_VISION_GUIDANCE_HPP

#include "vision_cross.hpp"

namespace vision
{
// 只借用本帧数据，不保存引用、不修改原轮廓和拐点。
struct GuidanceBorder
{
    const BorderTrace& raw;
    const std::vector<cv::Point2f>& path;
    const std::vector<BorderTurn>& corners;
    const std::vector<CornerType>& types;
};
struct GuidancePath
{
    VisionResult result;
    std::vector<cv::Point2f> center; // 仅选中的单侧推断中线，原图像素坐标
    const char* reason = "NO_PATH";
};

// 只画本帧有效结果实际采用的中线，不绘制未选候选或沿用失效帧路径。
void draw_guidance_path(cv::Mat& image, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance);

// 参考patch_line截取可信段；入环/环内允许保留连续弯曲段。
BorderTrace guidance_border_segment(const GuidanceBorder& border, bool follow_curve = false);

// 四角十字优先；普通双边输出不变，缺双边时才尝试已验证的法线候选。
// 环岛正式阶段按参考chose_line选侧，选中侧无效时不偷偷换侧。
// H仍是棋盘地面坐标：偏差只取逆投影后的原图像素，不直接使用毫米X。
GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const GuidanceBorder& left, const GuidanceBorder& right,
    const RingStatus& ring, const cv::Mat& image_to_ground, float road_width_mm,
    const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
    int top_y = 60);
}
#endif
