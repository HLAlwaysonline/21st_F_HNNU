#ifndef USER_APP_VISION_MAIN_PATH_HPP
#define USER_APP_VISION_MAIN_PATH_HPP
#include "vision_ring_guidance.hpp"
#include "vision_lookahead.hpp"

namespace vision {
struct MainPathFrame {
    StartLine start;
    BorderTrace left,right;
    std::vector<cv::Point2f> left_path,right_path;
    std::vector<BorderTurn> left_corners,right_corners;
    std::vector<CornerType> left_types,right_types;
    RoadTrace trace;
    CrossStraightPath cross;
    RingGuidanceFrame ring; // guidance始终为主程序实际输出；active()表示左环接管。
};
// 主程序每帧只扫一次左右边界；左环接管时跳过十字/普通自适应与预测。
class MainPathProcessor {
public:
    MainPathFrame update(const cv::Mat& binary,const DebugConfig& config,
        const cv::Mat& H,const cv::Mat& inverse,std::uint64_t frame,std::uint64_t timestamp,
        int top_y,const RingPatchTuning& tuning={});
    void reset() { *this=MainPathProcessor{}; }
private:
    CrossTracker cross_;
    GuidancePredictor predictor_;
    AdaptiveLookahead lookahead_;
    RingGuidance ring_;
};
}
#endif
