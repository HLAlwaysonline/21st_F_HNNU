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
    bool active() const
    { return ring.status.side==RingSide::Left && ring.status.stage!=RingPatchStage::Normal; }
};

// 已验证离线流程的实时入口；本轮只启用左环，右环仍留待单独验收。
// allow_entry=false时不抢占已确认的十字；进入左环后独立完成0..7流程。
class RingGuidance
{
public:
    RingGuidanceFrame update(const cv::Mat& binary, const StartLine& start,
        const BorderTrace& left, const BorderTrace& right,
        const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
        const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
        int top_y, bool allow_entry=true, const RingPatchTuning& tuning = {});
    void reset() { machine_.reset(); }
private:
    RingPatchMachine machine_;
};

// 绿：补边；红：选中中线/可靠前缀；蓝点：实际取得的前瞻。
void draw_ring_guidance(cv::Mat& image, const RingGuidanceFrame& frame);
}
#endif
