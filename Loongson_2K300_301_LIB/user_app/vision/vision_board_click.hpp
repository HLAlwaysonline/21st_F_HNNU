#ifndef USER_APP_VISION_BOARD_CLICK_HPP
#define USER_APP_VISION_BOARD_CLICK_HPP
#include "board_route.hpp"
#include <opencv2/core.hpp>
#include <string>
namespace vision {
// 仅冻结时生成一张图；TCP回传，不新增实时视频连接。
struct BoardClickSnapshot {
    std::uint64_t id=0,motion_epoch=0,gyro_motion_epoch=0;
    double left_position_mm=0,right_position_mm=0; // 冻结瞬间的每轮基准，防止复用冻结前的余量。
    int near_row=92; // 原图坐标，来自当前处理ROI的最后一行。
    cv::Mat bird,binary,H,inverse;
    double origin_x=0,origin_y=0,mm_per_pixel=0;
};
BoardClickSnapshot capture_board_click(const cv::Mat& binary,const cv::Mat& H,
    const cv::Mat& inverse,std::uint64_t frame,std::uint64_t motion_epoch,int near_row=92);
std::string board_click_json(const BoardClickSnapshot& snapshot);
const char* calibrate_board_click(const BoardClickSnapshot& snapshot,
    const std::array<cv::Point2f,4>& points,bool right,std::uint64_t token,
    cruise::BoardRouteCommand& command);
}
#endif
