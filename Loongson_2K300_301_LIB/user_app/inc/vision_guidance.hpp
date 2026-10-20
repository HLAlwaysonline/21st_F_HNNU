#ifndef USER_APP_VISION_GUIDANCE_HPP
#define USER_APP_VISION_GUIDANCE_HPP

#include "vision_cross.hpp"

namespace vision
{
struct GuidancePath
{
    VisionResult result;
    const char* reason = "NO_PATH";
};

// 仅显示本帧已有拐点：L/R为左右，D/U为下/上，?为分类未定；无效点不画。
void draw_detected_corners(cv::Mat& image, const std::vector<cv::Point2f>& points,
    const std::vector<BorderTurn>& corners, const std::vector<CornerType>& types,
    bool left_side);

// 1像素左右边界和有效选中中线；选中十字时画对应补线，不画旧法线候选。
// 失效帧仍显示本帧观测边界，但不绘制中线或沿用历史路径。
// 三条线首次到达前瞻行即停止；只裁显示，不修改识别用的远处轮廓。
void draw_guidance_path(cv::Mat& image,
                        const std::vector<cv::Point2f>& left,
                        const std::vector<cv::Point2f>& right, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance);

// 仅选择本帧双边中线或通过核验的十字补线；缺线时输出无效。
GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp_ms,
    int top_y = 60);
}
#endif
