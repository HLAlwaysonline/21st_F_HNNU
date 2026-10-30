#ifndef USER_APP_VISION_RING_GUIDANCE_HPP
#define USER_APP_VISION_RING_GUIDANCE_HPP

#include "vision_ring_patch.hpp"
#include "vision_guidance.hpp"

namespace vision
{
constexpr int kRingLookaheadNearY = 55; // 环岛55～80行策略独立于普通循迹自动前瞻。
enum class RingRoute : std::uint8_t {None,Left,Straight,Right};
struct RingGuidanceFrame
{
    RingPatchFrame ring;
    GuidancePath guidance;
    GuidancePath candidate_left, candidate_right; // 环向路线与对侧直行候选；按左右环选择。
    RingSide selected_boundary=RingSide::None;
    RingRoute selected_route=RingRoute::None; // 出口直行不等于跟随右转支路。
    const char* selection_reason="NORMAL_55";
    bool active() const
    { return ring.status.side!=RingSide::None && ring.status.stage!=RingPatchStage::Normal; }
};

// 从本帧入环V向内侧画框扫外环：左环首步向左，右环镜像。
// 只记录ROI内、非车体的真实白点；Unknown立即停止，不复制整图或分配标签图。
BorderTrace trace_ring_outer(const cv::Mat& binary, cv::Point entry_v,
    RingSide side, int top_y, int bottom_y, int max_steps=1200);

// 左右环共用六阶段、候选生成和质量检查；只切换内外侧，不复制或翻转整图。
// allow_entry=false时不抢占已确认的十字；进入环岛后独立完成1..6流程。
class RingGuidance
{
public:
    RingGuidanceFrame update(const cv::Mat& binary, const StartLine& start,
        const BorderTrace& left, const BorderTrace& right,
        const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
        const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
        int top_y, bool allow_entry=true, const RingPatchTuning& tuning = {},
        bool collect_candidates=false);
    void reset() { machine_.reset();exit_straight_=false; }
private:
    RingPatchMachine machine_;
    bool exit_straight_=false; // 第六阶段当前出环V确认后锁定直行，漏检/断流不退回左支路。
};

// 绿：特征补边；青：V向左扫出的外环；暗紫/橙：左右候选；红：所选中线；蓝：实际目标。
void draw_ring_guidance(cv::Mat& image, const RingGuidanceFrame& frame);
}
#endif
