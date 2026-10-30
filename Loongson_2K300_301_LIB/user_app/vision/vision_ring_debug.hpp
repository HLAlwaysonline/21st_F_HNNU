#ifndef USER_APP_VISION_RING_DEBUG_HPP
#define USER_APP_VISION_RING_DEBUG_HPP
#include "vision_ring_guidance.hpp"
#include <array>
#include <string>

namespace vision {
const std::array<const char*,21>& ring_tuning_keys();
int* ring_tuning_parameter(RingPatchTuning& tuning,const char* key,int& maximum);
bool set_ring_tuning_parameter(RingPatchTuning& tuning,const char* key,int value);
std::string ring_tuning_json(const RingPatchTuning& tuning);

struct RingDebugFrame {
    StartLine start;
    BorderTrace left,right;
    RingGuidanceFrame result;
    std::string reason;
};
// 独立调试支路只扫一次边界；普通道路/环内复用正常中线，发现阶段沿对侧直边接近。
class RingDebugProcessor {
public:
    void reset() { guidance_.reset(); }
    RingDebugFrame update(const cv::Mat& binary,const DebugConfig& config,
        const RingPatchTuning& tuning,const cv::Mat& H,const cv::Mat& inverse,
        std::uint64_t frame,std::uint64_t timestamp,int top_y,bool collect_candidates=false);
private:
    RingGuidance guidance_;
};
std::string ring_debug_json(const RingDebugFrame& frame, bool board=true);
void draw_ring_debug(cv::Mat& overlay,const RingDebugFrame& frame);
}
#endif
