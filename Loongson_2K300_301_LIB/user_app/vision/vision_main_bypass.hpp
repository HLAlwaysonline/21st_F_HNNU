#ifndef USER_APP_VISION_MAIN_BYPASS_HPP
#define USER_APP_VISION_MAIN_BYPASS_HPP
#include "vision_main_path.hpp"
#include "cruise_control.hpp"
namespace vision {
struct MainBypassConfig {
    bool enabled=false,right=false;
    unsigned revision=0;
    int near_y=65;
    cruise::BoardRouteCommand pattern; // P0为(0,0)，左绕相对毫米模板，启用时按当前道路方向对齐。
};
bool valid_main_bypass_config(const MainBypassConfig& config);
enum class MainBypassStage { Watching,Following,Recover,Cooldown,Fault,Ready };
struct MainBypassResult {
    VisionResult path;
    MainBypassStage stage=MainBypassStage::Watching;
    const char* reason="disabled";
    int target=0;
    std::array<cv::Point2f,4> points{};
    std::array<bool,4> projected{};
    std::vector<cv::Point2f> approach_line;
};
class MainBypassProcessor {
public:
    MainBypassResult update(const cv::Mat& binary,const DebugConfig& config,const MainPathFrame& frame,
        const cv::Mat& H,const cv::Mat& inverse,const MainBypassConfig& request,
        const cruise::MotorState& motor,std::uint64_t number,std::uint64_t ms);
    bool busy() const {return stage_==MainBypassStage::Following || stage_==MainBypassStage::Recover || stage_==MainBypassStage::Fault;}
    void reset() {*this=MainBypassProcessor{};}
private:
    MainBypassStage stage_=MainBypassStage::Watching;
    cruise::BoardRouteCommand route_;
    unsigned revision_=0;
    std::uint64_t token_=0,recover_since_=0,clear_since_=0,recover_started_=0;
    const char* reason_="disabled";
    GuidancePath last_lane_;
    cv::Mat route_to_image_;
    std::uint64_t ready_epoch_=0,ready_track_=0,approach_ms_=0;
};
void draw_main_bypass(cv::Mat& image,const MainBypassResult& result,int top,int bottom);
}
#endif
