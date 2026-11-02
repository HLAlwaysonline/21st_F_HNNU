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
    PathSource path_source = PathSource::None; // 当前可显示路径；不代表固定目标可用于控制。
    std::vector<cv::Point2f> center; // 已核验白区的连续中线；预测续段另标来源，不含车头遮挡。
    const char* reason = "NO_PATH";
    std::size_t direction_prefix_size = 0; // EDGE_MEETING连接前的可靠中线；连接段不参与方向拟合。
};

// 按角点截取本帧可信边界：首上角跳过近段，下角/未分类角截断远段。
BorderTrace select_guidance_border(const GuidanceBorder& border, cv::Size image_size);

enum class RingArcReason { BadInput, Blocked, TooShort, Ready };
struct RingArcTarget
{
    RingArcReason reason=RingArcReason::BadInput;
    cv::Point2f point{-1,-1};
};
// 仅供已选定的本帧环岛中线取点：从近端沿地面弧长前进，不要求经过固定图像行。
// 长度不足不外推；到目标的连续像素、左右相邻像素及车头遮挡检查失败均拒绝。
// Ready表示几何与白区核验通过，路线身份和动力门控仍由调用方负责。
RingArcTarget sample_ring_arc_target(const cv::Mat& binary,
    const std::vector<cv::Point2f>& center, const cv::Mat& image_to_ground,
    float distance_mm);

// 元素模块已选定本帧单边后，复用普通法线、白区和近端覆盖检查；不判断路线身份。
GuidancePath make_normal_guidance(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& segment, bool left_side, const cv::Mat& image_to_ground,
    const cv::Mat& ground_to_image, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp_ms, int top_y,float road_width_mm=445.0f);

// 本帧中线末段拟合方向；白区允许时续到前瞻，否则仅输出方向等效偏差。
// 方向兜底不画虚假交点、不续期可靠视觉；控制统一按预测处理。
class GuidancePredictor
{
public:
    void update(const cv::Mat& binary, const StartLine& start, const CrossStraightPath& cross,
        const DebugConfig& config, GuidancePath& path, int top_y);
private:
    std::uint64_t frame_ = 0, timestamp_ = 0;
};

// 仅显示本帧已有拐点：L/R为左右，D/U为下/上，?为分类未定；无效点不画。
void draw_detected_corners(cv::Mat& image, const std::vector<cv::Point2f>& points,
    const std::vector<BorderTurn>& corners, const std::vector<CornerType>& types,
    bool left_side);

// 1像素左右边界和有效选中中线；选中十字时画对应补线，不画旧法线候选。
// 未采用预测且指定前瞻不可达时，仅显示本帧可靠前缀；不绘制历史路径。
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

// 正式入口：完整构造可靠中线，在用户指定的原图y行采样；前瞻不截断中线。
// config.lookahead保留低层行距协议：目标y=起扫y−lookahead；不强制覆盖或自适应改变目标。
// 仅裁掉已知近端车头遮挡；黑区在近侧终止、十字等待仍拒绝，不重扫图。
// 贴框两侧实际相遇、缺少中线时，从起扫白段中点向相遇点连接；逐行白区核验，
// 碰黑即止并保留近侧连续前缀；只有前缀实际覆盖固定目标行才输出有效偏差。
GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const GuidanceBorder& left, const GuidanceBorder& right,
    const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
    const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
    int top_y = 60);
}
#endif
