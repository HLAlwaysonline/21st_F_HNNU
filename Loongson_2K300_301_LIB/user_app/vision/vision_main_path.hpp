#ifndef USER_APP_VISION_MAIN_PATH_HPP
#define USER_APP_VISION_MAIN_PATH_HPP
#include "vision_ring_guidance.hpp"
#include "vision_lookahead.hpp"
#include "vision_board.hpp"

namespace vision {
struct MainPathFrame {
    StartLine start;
    BorderTrace left,right;
    std::vector<cv::Point2f> left_path,right_path;
    std::vector<BorderTurn> left_corners,right_corners;
    std::vector<CornerType> left_types,right_types;
    RoadTrace trace;
    CrossStraightPath cross;
    RingGuidanceFrame ring; // guidance始终为主程序实际输出；active()表示环岛接管。
    BoardTrack board; // 当前仅观察目标板底座，不改变环岛/十字/普通循迹输出。
};
// 主程序每帧只扫一次左右边界；环岛接管时跳过十字/普通自适应与预测。
class MainPathProcessor {
public:
    MainPathFrame update(const cv::Mat& binary,const DebugConfig& config,
        const cv::Mat& H,const cv::Mat& inverse,std::uint64_t frame,std::uint64_t timestamp,
        int top_y,const RingPatchTuning& tuning={},bool bypass_active=false,bool bypass_enabled=false);
    void reset() { *this=MainPathProcessor{}; }
private:
    CrossTracker cross_;
    GuidancePredictor predictor_;
    AdaptiveLookahead lookahead_;
    RingGuidance ring_;
    BoardBaseTracker board_;
};
}
#endif
