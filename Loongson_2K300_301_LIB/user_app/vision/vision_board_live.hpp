#ifndef USER_APP_VISION_BOARD_LIVE_HPP
#define USER_APP_VISION_BOARD_LIVE_HPP
#include "vision_board_debug.hpp"
#include "vision_guidance.hpp"
#include "vision_board_plan.hpp"
#include <string>
namespace vision {
struct BoardLiveTuning {
    BoardDebugTuning stages;
    int vehicle_width_mm=0,margin_mm=0; // 0车宽表示未标定，遇板后不输出绕行控制路径。
    BoardDirection direction=BoardDirection::Left;
    int plan_mode=0; // 0保留边界偏移联调；1为用户指定的四点几何预览，禁止巡航。
    BoardPlanTuning plan;
};
bool valid_board_live_tuning(const BoardLiveTuning& tuning);
std::string board_live_values(const BoardLiveTuning& tuning);
struct BoardLiveFrame {
    BoardDebugFrame state;
    BorderTrace left,right;
    GuidancePath path;
    BoardFourPointPlan plan;
};
class BoardLiveProcessor {
public:
    BoardLiveFrame update(const cv::Mat& image,const DebugConfig& config,const BoardLiveTuning& tuning,
        const cv::Mat& H,const cv::Mat& inverse,std::uint64_t frame,std::uint64_t ms,int top);
    void reset() { *this=BoardLiveProcessor{}; }
private:
    BoardDebugProcessor stages_;
};
std::string board_live_json(const BoardLiveFrame& frame);
void draw_board_live(cv::Mat& image,const BoardLiveFrame& frame,const BoardLiveTuning& tuning);
}
#endif
