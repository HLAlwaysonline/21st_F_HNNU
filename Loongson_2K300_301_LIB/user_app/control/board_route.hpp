#ifndef USER_APP_BOARD_ROUTE_HPP
#define USER_APP_BOARD_ROUTE_HPP
#include <array>
#include <cstdint>
namespace cruise {
struct RoutePoint { double x=0,y=0; }; // 毫米：车轴初始位置为0，右为x正，前为y正。
struct BoardRouteCommand {
    bool valid=false;
    bool stop=false; // 主程序规划/回归失败，立即停车，不使用普通丢线缓降。
    bool continuous=false; // 主程序使用；独立调试仍按原来的停车完成方式。
    bool lane_valid=false;
    double lane_deviation_px=0;
    std::uint64_t token=0;
    std::array<RoutePoint,4> points{};
    double final_heading_deg=0;
    double arrival_forward_mm=0,arrival_slope=0; // 裁切下沿在当前车体地面系：y=forward+slope*x。
    double speed_mps=.16,accel_mps2=.4,decel_mps2=.6;
};
enum class RouteStage {Idle,Align,Drive,FinalAlign,Done,Fault};
struct BoardRouteFeedback {
    std::uint64_t token=0;
    RouteStage stage=RouteStage::Idle;
    int target=0;
    double x=0,y=0,heading_deg=0,distance_mm=0,heading_error_deg=0;
    double speed_mps=0,yaw_dps=0;
    double speed_limit_mps=0,lookahead_mm=40,cross_track_mm=0,yaw_limit_dps=0;
    bool allow_black=false;
    const char* reason="idle";
};
bool valid_board_route(const BoardRouteCommand& route);
// 由5ms控制线程喂真实速度、已校正方向的角速度及实际时间间隔；不使用图像帧数推进。
class BoardRouteFollower {
public:
    BoardRouteFeedback update(const BoardRouteCommand& route,double dt,double yaw_dps,
        double left_mps,double right_mps,double max_speed_mps,double max_yaw_dps);
    bool active() const {return out_.stage!=RouteStage::Idle;}
    bool completed_continuous() const {return route_.continuous && out_.stage==RouteStage::Done;}
    void reset() { *this=BoardRouteFollower{}; }
private:
    BoardRouteFeedback follow_continuous(double dt,double yaw,double max_speed,double max_yaw);
    BoardRouteCommand route_;
    BoardRouteFeedback out_;
    double elapsed_=0,settled_=0,off_path_=0,turn_lag_=0,recovery_travel_=0;
};
}
#endif
