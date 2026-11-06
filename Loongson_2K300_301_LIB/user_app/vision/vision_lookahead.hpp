#ifndef USER_VISION_LOOKAHEAD_HPP
#define USER_VISION_LOOKAHEAD_HPP

#include "vision_guidance.hpp"

namespace vision
{
// 按道路形状在原图43～61（裁切后18～36）内自动选择前瞻。
constexpr int kLookaheadFarY = 43;
constexpr int kLookaheadNearY = 61;

// 保存的是动态策略的近端基准，实际前瞻逐帧选择，不把上一次目标行保存为固定值。
bool adaptive_lookahead_config(DebugConfig& config);

class AdaptiveLookahead
{
public:
    GuidancePath select(const cv::Mat& binary, const StartLine& start,
        const RoadTrace& observed, CrossTracker& tracker, CrossStraightPath& cross,
        const GuidanceBorder& left, const GuidanceBorder& right,
        const cv::Mat& image_to_ground, const cv::Mat& ground_to_image,
        const DebugConfig& config, std::uint64_t frame, std::uint64_t timestamp_ms,
        int top_y);
private:
    int target_y_ = kLookaheadNearY;
};
}
#endif
