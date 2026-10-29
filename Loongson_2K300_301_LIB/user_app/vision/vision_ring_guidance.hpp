#ifndef USER_APP_VISION_RING_GUIDANCE_HPP
#define USER_APP_VISION_RING_GUIDANCE_HPP

#include "vision_ring_patch.hpp"
#include "vision_guidance.hpp"

namespace vision
{
struct RingGuidanceFrame
{
    RingPatchFrame ring;
    GuidancePath guidance;
    GuidancePath candidate_left, candidate_right; // 左向路线及另一候选；重获外环时参考侧可不同。
    RingSide selected_boundary=RingSide::None;
    RingSide selected_route=RingSide::None; // 路线方向；不与参考边界侧混用。
    const char* selection_reason="NORMAL_55";
    bool active() const
    { return ring.status.side!=RingSide::None && ring.status.stage!=RingPatchStage::Normal; }
};

// 从本帧入环V向内侧画框扫外环：左环首步向左，右环镜像。
// 只记录ROI内、非车体的真实白点；Unknown立即停止，不复制整图或分配标签图。
BorderTrace trace_ring_outer(const cv::Mat& binary, cv::Point entry_v,
    RingSide side, int top_y, int bottom_y, int max_steps=1200);

// 只启用左环六阶段路径；右环保留分类显示，不生成环岛中线。
// allow_entry=false时不抢占已确认的十字；进入左环后独立完成1..6流程。
class RingGuidance
{
public:
    RingGuidanceFrame update(const cv::Mat& binary, const StartLine& start,
        const BorderTrace& left, const BorderTrace& right,
        const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
        const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
        int top_y, bool allow_entry=true, const RingPatchTuning& tuning = {},
        bool collect_candidates=false);
    void reset() { machine_.reset(); }
private:
    RingPatchMachine machine_;
};

// 绿：特征补边；青：V向左扫出的外环；暗紫/橙：左右候选；红：所选中线；蓝：实际目标。
void draw_ring_guidance(cv::Mat& image, const RingGuidanceFrame& frame);
}
#endif
