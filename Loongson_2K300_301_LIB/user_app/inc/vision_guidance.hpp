#ifndef USER_APP_VISION_GUIDANCE_HPP
#define USER_APP_VISION_GUIDANCE_HPP

#include "vision_cross.hpp"

namespace vision
{
// 借用本帧已有边界和角点，单边推算不重新扫图。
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
    std::vector<cv::Point2f> center; // 仅选中的单边推算中线，用于统一细线显示。
    const char* reason = "NO_PATH";
};

// 仅显示本帧已有拐点：L/R为左右，D/U为下/上，?为分类未定；无效点不画。
void draw_detected_corners(cv::Mat& image, const std::vector<cv::Point2f>& points,
    const std::vector<BorderTurn>& corners, const std::vector<CornerType>& types,
    bool left_side);

// 1像素左右边界和有效选中中线；选中十字时画对应补线，不画旧法线候选。
// 失效帧仍显示本帧观测边界，但不绘制中线或沿用历史路径。
// 显示本帧可靠轮廓的完整范围；前瞻行画红色横线，有效中线交点画紫点。
void draw_guidance_path(cv::Mat& image,
                        const BorderTrace& left, const BorderTrace& right, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance);

// 仅选择本帧双边中线或通过核验的十字补线；缺线时输出无效。
GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp_ms,
    int top_y = 60);

// 正式入口：原目标优先，普通缺线时复用可信双边/唯一单边的连续路径缩短前瞻。
// config.lookahead为上限，下限min(40,上限)；实际目标以result.target_y为准。
// 不绕过黑区或十字等待，不重扫图；H及逆矩阵由启动时传入。
GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const GuidanceBorder& left, const GuidanceBorder& right,
    const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
    const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
    int top_y = 60);
}
#endif
