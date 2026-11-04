#ifndef USER_VISION_LOOKAHEAD_HPP
#define USER_VISION_LOOKAHEAD_HPP

#include "vision_guidance.hpp"

namespace vision
{
// 道路形状仍参考原图43～61（裁切后18～36）；高速普通循迹最多额外远看8行。
constexpr int kLookaheadFarY = 43;
constexpr int kLookaheadNearY = 61;
// 首版待实车标定：基准0.7m/s以上每增加1m/s远看10行，上限8行，速度滤波100ms。
constexpr double kLookaheadSpeedReferenceMps = 0.7;
constexpr double kLookaheadSpeedRowsPerMps = 10.0;
constexpr int kLookaheadSpeedExtraRows = 8;
constexpr double kLookaheadSpeedFilterMs = 100.0;

// 设置的基础目标须严格>2m/s才允许外扩；幅度仍取实测轮速。
// 复用运行层只读快照；停车/独立调试、过期或异常轮速不扩大前瞻。
double lookahead_speed_mps(const cruise::MotorState& state);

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
        int top_y, double forward_mps = 0.0);
private:
    int target_y_ = kLookaheadNearY;
    double speed_mps_ = 0.0;
    std::uint64_t speed_timestamp_ms_ = 0;
};
}
#endif
