#include "vision_debug_server.hpp"
#include <opencv2/imgproc.hpp>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cassert>
#include <sstream>
#include <iostream>
namespace {
std::string ask(int fd,const std::string& line="") {
    if(!line.empty()) {const auto s=line+'\n';assert(send(fd,s.data(),s.size(),MSG_NOSIGNAL)==ssize_t(s.size()));}
    std::string out;char c;while(recv(fd,&c,1,0)==1 && c!='\n')out+=c;assert(!out.empty());return out;
}
std::uint64_t ms() {return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
}
int main() {
    using namespace vision;using namespace cruise;
    std::atomic<bool> running{true};MotorState motor;motor.powered=motor.yaw_valid=true;motor.control_age_ms=0;motor.motion_epoch=3;motor.left_position_mm=100.9;motor.right_position_mm=-42.1;
    int starts=0,stops=0;
    DebugServer server(running,"/dev/null",[&]{return motor;},{},[&](RingDriveAction a)->const char* {
        if(a==RingDriveAction::Start) {++starts;motor.board_cruise=true;motor.mode=MotorMode::Cruise;}
        else if(a==RingDriveAction::Stop || a==RingDriveAction::Close) {++stops;motor.board_cruise=false;motor.mode=MotorMode::Stopped;}
        return nullptr;
    });assert(server.start());const int fd=socket(AF_INET,SOCK_STREAM,0);assert(fd>=0);
    timeval timeout{2,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(8091);addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    assert(connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0);assert(ask(fd)=="BOARDVISION 5");
    assert(ask(fd,"BYPASS_OPEN").find("BYPASS_CONFIG 5 ")==0);
    assert(ask(fd,"BYPASS_SET 4 65 20 84 220 600 190 0 45 20 30 20 0 2")=="ERR bypass_syntax");
    assert(ask(fd,"BYPASS_SET 5 65 20 84 220 600 190 0 45 20 30 20 240 500 800 0 2").find("BYPASS_CONFIG 5 ")==0);
    assert(ask(fd,"BYPASS_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos && !starts);
    assert(ask(fd,"BYPASS_CAPTURE").find("BYPASS_CONFIG 5 ")==0);
    auto request=server.board_request();assert(request.capture_requested);
    cv::Mat binary(120,160,CV_8UC1,cv::Scalar(0));binary(cv::Rect(60,25,40,68)).setTo(255);
    const cv::Mat H=(cv::Mat_<double>(3,3)<<10,0,-800,0,10,0,0,0,1);cv::Mat inverse;cv::invert(H,inverse);
    BoardLiveFrame frame;
    auto freeze=[&] {
        frame.capture=capture_board_click(binary,H,inverse,77,motor.motion_epoch);
        frame.capture.left_position_mm=motor.left_position_mm;frame.capture.right_position_mm=motor.right_position_mm;
        frame.capture.gyro_motion_epoch=motor.gyro_motion_epoch;
        server.publish_board(frame,server.board_request().revision);
    };
    freeze();
    const auto response=ask(fd,"BYPASS_GET");assert(response.find("BYPASS_CAPTURE 5 ")==0 && response.size()>40000);
    std::ostringstream points;points<<"BYPASS_POINTS 5 77";
    for(const auto& p:std::array<cv::Point2f,4>{{{80,88},{57,75},{57,58},{80,49}}})
        points<<' '<<(p.x*10-800-frame.capture.origin_x)/frame.capture.mm_per_pixel<<' '<<(p.y*10-frame.capture.origin_y)/frame.capture.mm_per_pixel;
    motor.control_age_ms=21;assert(ask(fd,points.str())=="ERR capture_control_stale");motor.control_age_ms=0;
    motor.yaw_valid=false;assert(ask(fd,points.str())=="ERR capture_imu_stale");motor.yaw_valid=true;
    motor.mode=MotorMode::Manual;assert(ask(fd,points.str())=="ERR capture_not_stopped");motor.mode=MotorMode::Stopped;
    const auto wrong_id=std::string("BYPASS_POINTS 5 78")+points.str().substr(18);
    assert(ask(fd,wrong_id)=="ERR capture_id_mismatch");
    // 冻结前余量不影响冻结后基准：旧全局计数可变化，但±0.23mm不能使四点失效。
    ++motor.motion_epoch;motor.left_position_mm+=.23;motor.right_position_mm-=.23;
    assert(ask(fd,points.str()).find("BYPASS_CONFIG 5 ")==0);
    motor.left_position_mm+=3.1;assert(ask(fd,points.str())=="ERR capture_wheel_moved");
    motor.left_position_mm=100.9;motor.right_position_mm=-42.1;
    assert(ask(fd,points.str())=="ERR capture_wheel_moved"); // 推回也不能恢复旧冻结。
    ask(fd,"BYPASS_CAPTURE");freeze();ask(fd,"BYPASS_GET");
    ++motor.gyro_motion_epoch;assert(ask(fd,points.str())=="ERR capture_yaw_moved");
    ask(fd,"BYPASS_CAPTURE");freeze();ask(fd,"BYPASS_GET");
    assert(ask(fd,points.str()).find("BYPASS_CONFIG 5 ")==0);
    request=server.board_request();assert(request.tuning.route.valid && !request.tuning.route_to_image.empty());
    assert(request.tuning.route.speed_mps==.24 && request.tuning.route.accel_mps2==.5 && request.tuning.route.decel_mps2==.8);
    BoardLiveProcessor renderer;
    auto projected=renderer.update(binary,request.config,request.tuning,H,inverse,100,100,25,motor);
    assert(projected.route_visible[0] && std::abs(projected.route_image[0].y-88)<.01);
    motor.route.token=request.tuning.route.token;motor.route.y=40;
    projected=renderer.update(binary,request.config,request.tuning,H,inverse,101,105,25,motor);
    assert(projected.arrival_row==92 && projected.route_visible[0] && std::abs(projected.route_image[0].y-92)<.01);
    cv::Mat overlay;cv::cvtColor(binary,overlay,cv::COLOR_GRAY2BGR);draw_board_live(overlay,projected,request.tuning);
    assert(overlay.at<cv::Vec3b>(92,159)[0]==255);
    ++motor.route.token;
    projected=renderer.update(binary,request.config,request.tuning,H,inverse,102,110,25,motor);
    assert(std::abs(projected.route_image[0].y-88)<.01); // 不把上一条路线的末次位姿画到新路径上。
    motor.route.y=0;
    frame.path.result.board_route=request.tuning.route;frame.path.result.source=PathSource::BoardRoute;
    frame.path.result.valid=frame.path.result.target_found=true;frame.path.result.timestamp_ms=ms();
    assert(!server.board_path(frame,request.revision+1).valid);
    assert(server.board_path(frame,request.revision).valid);
    motor.right_position_mm+=3.1;assert(!server.board_path(frame,request.revision).valid);
    assert(ask(fd,"BYPASS_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos && !starts);
    motor.right_position_mm-=3.1;assert(!server.board_path(frame,request.revision).valid);
    ask(fd,"BYPASS_CAPTURE");freeze();ask(fd,"BYPASS_GET");
    assert(ask(fd,points.str()).find("BYPASS_CONFIG 5 ")==0);
    request=server.board_request();frame.path.result.board_route=request.tuning.route;
    frame.path.result.timestamp_ms=ms();server.board_path(frame,request.revision);
    motor.route.token=request.tuning.route.token;motor.route.speed_mps=.12;
    motor.route.lookahead_mm=80;motor.route.cross_track_mm=12;motor.route.speed_limit_mps=.1;motor.target_yaw_dps=-25;motor.route.yaw_limit_dps=180;
    const auto started=ask(fd,"BYPASS_CRUISE 1");
    assert(started.find("\"running\":true")!=std::string::npos && started.find("\"route_target_mps\":0.12")!=std::string::npos && starts==1);
    assert(started.find("\"lookahead_mm\":80")!=std::string::npos && started.find("\"cross_track_mm\":12")!=std::string::npos &&
           started.find("\"speed_limit_mps\":0.1")!=std::string::npos && started.find("\"target_yaw_dps\":-25")!=std::string::npos &&
           started.find("\"yaw_limit_dps\":180")!=std::string::npos);
    motor.left_position_mm+=20;assert(server.board_path(frame,request.revision).valid); // 运行后的实际位移不重置已锁定路线。
    assert(ask(fd,"BYPASS_CAPTURE")=="ERR capture_stopped_mode2_required");
    assert(ask(fd,"BYPASS_CRUISE 0").find("\"route_target_mps\":0,")!=std::string::npos);assert(!motor.board_cruise);
    assert(!server.board_path(frame,request.revision).valid);
    ask(fd,"BYPASS_CRUISE 1");assert(starts==1); // 停车后不可重跑旧轴心坐标。
    close(fd);running=false;
    std::cout<<"PASS schema5 freeze/click TCP, no auto start, stale/moved revision, run-scoped path and no old-route restart\n";
}
