#ifndef USER_APP_VISION_BOARD_PLAN_HPP
#define USER_APP_VISION_BOARD_PLAN_HPP
#include "vision_board.hpp"
#include <array>
namespace vision {
struct BoardPlanTuning {
    int angle_deg=45,out_cm=20,pass_cm=30,return_cm=20;
};
bool valid_board_plan_tuning(const BoardPlanTuning& tuning);
// 第二步：本帧四点几何预览，单位毫米。不是车轴定位、到点状态或可直接驱动的轨迹。
struct BoardFourPointPlan {
    bool generated=false,projected=false;
    const char* reason="WAIT_NEAR_BASE";
    std::array<cv::Point2f,4> local{},image{}; // local: x向右，y向前；P0为本次规划起点。
    std::array<bool,4> visible{};
};
BoardFourPointPlan make_board_four_point_plan(BoardDirection direction,const BoardPlanTuning& tuning);
// 用本帧可见道路的近端点与方向放置预览，不把近端参考点冒充真实车轴。
void project_board_four_point_plan(BoardFourPointPlan& plan,cv::Point2f origin,cv::Point2f forward,
    const cv::Mat& image_to_ground,const cv::Mat& ground_to_image);
void draw_board_four_point_plan(cv::Mat& image,const BoardFourPointPlan& plan);
}
#endif
