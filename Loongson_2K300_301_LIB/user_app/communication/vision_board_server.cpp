#include "vision_debug_server.hpp"
#include <chrono>
#include <sstream>
#include <sys/socket.h>
#include <cerrno>
#include <cmath>
namespace vision {
namespace {
std::uint64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool reply_line(int fd,const std::string& text) {
    std::size_t sent=0;
    while(sent<text.size()) {
        const auto n=send(fd,text.data()+sent,text.size()-sent,MSG_NOSIGNAL);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)return false;
        sent+=static_cast<std::size_t>(n);
    }
    return true;
}
}
DebugServer::BoardRequest DebugServer::board_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    if(board_.active && now_ms()>=board_until_ms_) {
        if(board_drive_)board_drive_(cruise::RingDriveAction::Close);
        board_.active=board_driving_=false;board_control_path_={};board_result_.clear();
    }
    return board_;
}
void DebugServer::close_board() {
    std::lock_guard<std::mutex> lock(mutex_);
    if(board_.active && board_drive_)board_drive_(cruise::RingDriveAction::Close);
    board_.active=board_driving_=false;board_control_path_={};board_result_.clear();board_drive_reason_="stopped";board_.tuning.route={};board_.capture_requested=false;board_capture_={};board_capture_motion_=cruise::MotionSource::None;board_capture_reply_.clear();
}
VisionResult DebugServer::board_path(const BoardLiveFrame& frame,unsigned revision) {
    std::lock_guard<std::mutex> lock(mutex_);VisionResult path;
    const auto motion=capture_motion(motor_read_?motor_read_():cruise::MotorState{});
    if(board_.active && (board_.tuning.plan_mode==0 || (board_.tuning.plan_mode==2 &&
        board_.tuning.route.valid && (board_driving_ || (!board_route_used_ && motor_read_ &&
        motion==cruise::MotionSource::None)))) && board_.revision==revision && now_ms()<board_until_ms_)path=frame.path.result;
    if(board_.tuning.plan_mode==2 && (path.source!=PathSource::BoardRoute || !cruise::valid_board_route(path.board_route) ||
        path.board_route.token!=board_.tuning.route.token))path={};
    if(board_.tuning.plan_mode==0 && path.board_route.valid)path={};
    path.board_debug=true;board_control_path_=path;return path;
}
cruise::MotionSource DebugServer::capture_motion(const cruise::MotorState& m) const {
    if(!board_capture_.id)return cruise::MotionSource::None;
    if(board_capture_motion_==cruise::MotionSource::None) {
        if(!std::isfinite(m.left_position_mm) || !std::isfinite(m.right_position_mm) ||
            std::abs(m.left_position_mm-board_capture_.left_position_mm)>=cruise::kStationaryWheelToleranceMm ||
            std::abs(m.right_position_mm-board_capture_.right_position_mm)>=cruise::kStationaryWheelToleranceMm)
            board_capture_motion_=cruise::MotionSource::Encoder;
        else if(m.gyro_motion_epoch!=board_capture_.gyro_motion_epoch)board_capture_motion_=cruise::MotionSource::Gyro;
    }
    return board_capture_motion_; // 超限后即使推回原位也须重新冻结。
}
std::string DebugServer::board_drive_json() const {
    const auto motor=motor_read_?motor_read_():cruise::MotorState{};std::ostringstream s;
    const auto motion=capture_motion(motor);
    s<<"{\"supported\":"<<(board_drive_?"true":"false")<<",\"running\":"<<(motor.board_cruise?"true":"false")
     <<",\"powered\":"<<(motor.powered?"true":"false")<<",\"speed_mps\":"<<motor.target_mps
     <<",\"reason\":\""<<board_drive_reason_<<"\",\"left_pwm\":"<<motor.left_pwm<<",\"right_pwm\":"<<motor.right_pwm
     <<",\"yaw_valid\":"<<(motor.yaw_valid?"true":"false")<<",\"yaw_dps\":"<<motor.measured_yaw_dps
     <<",\"left_mps\":"<<motor.left_mps<<",\"right_mps\":"<<motor.right_mps
     <<",\"route_speed_mps\":"<<board_.tuning.route_speed_mmps*.001<<",\"route_target_mps\":"
     <<(motor.board_cruise && motor.route.token==board_.tuning.route.token?motor.route.speed_mps:0)
     <<",\"motion_source\":"<<static_cast<int>(motor.motion_source)<<",\"motion_epoch\":"<<motor.motion_epoch<<",\"route\":{\"stage\":"<<static_cast<int>(motor.route.stage)
     <<",\"target\":"<<motor.route.target<<",\"x_mm\":"<<motor.route.x<<",\"y_mm\":"<<motor.route.y
     <<",\"heading_deg\":"<<motor.route.heading_deg<<",\"distance_mm\":"<<motor.route.distance_mm
     <<",\"speed_limit_mps\":"<<motor.route.speed_limit_mps<<",\"lookahead_mm\":"<<motor.route.lookahead_mm
     <<",\"cross_track_mm\":"<<motor.route.cross_track_mm<<",\"target_yaw_dps\":"<<motor.target_yaw_dps
     <<",\"yaw_limit_dps\":"<<motor.route.yaw_limit_dps
     <<",\"allow_black\":"<<(motor.route.allow_black?"true":"false")<<",\"reason\":\""<<motor.route.reason<<"\"}"
     <<",\"route_used\":"<<(board_route_used_?"true":"false")
     <<",\"route_ready\":"<<(board_.tuning.route.valid && !board_route_used_ && motion==cruise::MotionSource::None?"true":"false")
     <<",\"control_age_ms\":"<<motor.control_age_ms<<'}';return s.str();
}
std::string DebugServer::board_config_line() const {
    return "BYPASS_CONFIG 5 {\"revision\":"+std::to_string(board_.revision)+",\"values\":"+
        board_live_values(board_.tuning)+",\"drive\":"+board_drive_json()+"}\n";
}
void DebugServer::publish_board(const BoardLiveFrame& frame,unsigned revision) {
    auto text=board_live_json(frame);text.pop_back();std::lock_guard<std::mutex> lock(mutex_);
    if(!board_.active || board_.revision!=revision)return;
    if(board_.capture_requested && frame.capture.id && now_ms()<=board_capture_until_ms_) {
        board_capture_=frame.capture;board_capture_motion_=cruise::MotionSource::None;board_.capture_requested=false;
        board_capture_reply_="BYPASS_CAPTURE 5 "+board_click_json(board_capture_)+"\n";
    }
    board_result_="BYPASS 5 "+text+",\"revision\":"+std::to_string(revision)+",\"values\":"+
        board_live_values(board_.tuning)+",\"drive\":"+board_drive_json()+"}\n";
}
bool DebugServer::board_command(int client,const std::string& line) {
    if(line=="BYPASS_CLOSE") {close_board();return reply_line(client,"BYPASS_CLOSED 5\n");}
    if(line=="BYPASS_OPEN")close_ring();
    board_request();
    std::string reply;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if(line=="BYPASS_OPEN") {
            if(board_.active && board_drive_)board_drive_(cruise::RingDriveAction::Close);
            const auto error=board_drive_?board_drive_(cruise::RingDriveAction::Open):nullptr;
            board_driving_=false;board_result_.clear();board_control_path_={};board_drive_reason_="stopped";
            board_capture_={};board_capture_motion_=cruise::MotionSource::None;board_capture_reply_.clear();board_route_used_=false;board_.capture_requested=false;
            if(error) {board_.active=false;reply=std::string("ERR ")+error+'\n';}
            else {
                board_.active=true;++board_.revision;board_.config=config_;board_.tuning={};
                board_.config.bottom_skip=27;board_.config.min_width=6;board_.config.max_shift=18;
                board_.config.lookahead=37; // 独立状态机使用25～92行，目标55行；不改普通窗口配置。
                board_until_ms_=now_ms()+2000;reply=board_config_line();
            }
        } else if(!board_.active)reply="ERR bypass_inactive\n";
        else if(line=="BYPASS_CRUISE 0" || line=="BYPASS_CRUISE 1") {
            const bool start=line=="BYPASS_CRUISE 1";const auto now=now_ms();
            const auto& p=board_control_path_;
            const auto motor=motor_read_?motor_read_():cruise::MotorState{};
            const auto motion=capture_motion(motor);
            const bool mode=board_.tuning.plan_mode==0 || (board_.tuning.plan_mode==2 && !board_route_used_ &&
                board_.tuning.route.valid && motion==cruise::MotionSource::None);
            const bool valid=mode && p.valid && p.target_found && p.board_debug && !p.ring_debug &&
                p.source!=PathSource::TrendPrediction && p.timestamp_ms<=now && now-p.timestamp_ms<=100;
            const char* error=!board_drive_?"unsupported":start&&!valid?"vision":
                board_drive_(start?cruise::RingDriveAction::Start:cruise::RingDriveAction::Stop);
            if(error && board_driving_ && board_drive_)board_drive_(cruise::RingDriveAction::Stop);
            board_driving_=start&&!error;
            if(board_driving_ && board_.tuning.plan_mode==2)board_route_used_=true;
            board_drive_reason_=error?error:start?"running":"stopped";
            board_until_ms_=now+2000;reply="BYPASS_DRIVE 5 "+board_drive_json()+"\n";
        } else if(line=="BYPASS_CAPTURE") {
            const auto m=motor_read_?motor_read_():cruise::MotorState{};
            if(board_.tuning.plan_mode!=2 || board_driving_ || m.mode!=cruise::MotorMode::Stopped)reply="ERR capture_stopped_mode2_required\n";
            else {
                board_.tuning.route={};++board_.revision;board_result_.clear();board_control_path_={};
                board_capture_={};board_capture_motion_=cruise::MotionSource::None;board_capture_reply_.clear();board_route_used_=false;
                board_.capture_requested=true;board_capture_until_ms_=now_ms()+1500;board_until_ms_=now_ms()+2000;
                reply=board_config_line();
            }
        } else if(line.compare(0,16,"BYPASS_POINTS 5 ")==0) {
            std::istringstream in(line.substr(16));std::uint64_t id=0;std::array<cv::Point2f,4> points;std::string extra;
            bool valid=bool(in>>id);for(auto& p:points)valid=valid && bool(in>>p.x>>p.y);
            const auto m=motor_read_?motor_read_():cruise::MotorState{};
            if(!valid || (in>>extra))reply="ERR click_syntax\n";
            else if(board_.tuning.plan_mode!=2)reply="ERR capture_mode_changed\n";
            else if(!board_capture_.id || id!=board_capture_.id)reply="ERR capture_id_mismatch\n";
            else if(board_driving_ || m.mode!=cruise::MotorMode::Stopped)reply="ERR capture_not_stopped\n";
            else if(m.control_age_ms>20)reply="ERR capture_control_stale\n";
            else if(!m.yaw_valid)reply="ERR capture_imu_stale\n";
            else if(capture_motion(m)!=cruise::MotionSource::None) {
                reply=board_capture_motion_==cruise::MotionSource::Encoder?"ERR capture_wheel_moved\n":"ERR capture_yaw_moved\n";
            }
            else {
                cruise::BoardRouteCommand route;
                const auto error=calibrate_board_click(board_capture_,points,board_.tuning.direction==BoardDirection::Right,board_.revision+1,route);
                if(error)reply=std::string("ERR ")+error+'\n';
                else {
                    const double gx=board_capture_.origin_x+points[0].x*board_capture_.mm_per_pixel;
                    const double gy=board_capture_.origin_y+points[0].y*board_capture_.mm_per_pixel;
                    const cv::Mat local_to_ground=(cv::Mat_<double>(3,3)<<1,0,gx,0,-1,gy+route.points[0].y,0,0,1);
                    board_.tuning.route_to_image=board_capture_.inverse*local_to_ground;
                    route.speed_mps=board_.tuning.route_speed_mmps*.001;
                    route.accel_mps2=board_.tuning.route_accel_mmps2*.001;route.decel_mps2=board_.tuning.route_decel_mmps2*.001;
                    board_.tuning.route=route;++board_.revision;board_control_path_={};board_result_.clear();board_route_used_=false;
                    reply=board_config_line();
                }
            }
            board_until_ms_=now_ms()+2000;
        } else if(line=="BYPASS_GET") {
            board_until_ms_=now_ms()+2000;
            if(board_driving_ && board_drive_) {
                if(const auto error=board_drive_(cruise::RingDriveAction::Keep)) {
                    board_drive_(cruise::RingDriveAction::Stop);board_driving_=false;board_drive_reason_=error;
                }
            }
            if(!board_capture_reply_.empty()) {reply=board_capture_reply_;board_capture_reply_.clear();}
            else if(board_.capture_requested && now_ms()>board_capture_until_ms_) {
                board_.capture_requested=false;reply="ERR capture_needs_fresh_stopped_target_at_row\n";
            }
            else if(board_result_.empty())reply="BYPASS_WAIT 5\n";
            else {
                reply=board_result_;reply.erase(reply.rfind(",\"drive\":"));reply+=",\"drive\":"+board_drive_json()+"}\n";
            }
        } else if(line.compare(0,13,"BYPASS_SET 5 ")==0) {
            auto candidate=board_.tuning;auto& s=candidate.stages;int right=-1;std::string extra;
            std::istringstream in(line.substr(13));
            const bool valid=bool(in>>s.near_y>>s.side_pixels>>s.side_y>>s.lost_ms>>s.recover_ms>>
                candidate.vehicle_width_mm>>candidate.margin_mm>>candidate.plan.angle_deg>>candidate.plan.out_cm>>
                candidate.plan.pass_cm>>candidate.plan.return_cm>>candidate.route_speed_mmps>>
                candidate.route_accel_mmps2>>candidate.route_decel_mmps2>>right>>candidate.plan_mode) &&
                !(in>>extra) && (right==0 || right==1);
            candidate.direction=right==1?BoardDirection::Right:BoardDirection::Left;
            if(!valid || !valid_board_live_tuning(candidate))reply="ERR bypass_range\n";
            else if(board_driving_)reply="ERR bypass_running\n";
            else {
                candidate.route={};board_capture_={};board_capture_motion_=cruise::MotionSource::None;board_capture_reply_.clear();board_.capture_requested=false;board_route_used_=false;
                board_.tuning=candidate;++board_.revision;board_result_.clear();board_control_path_={};
                board_until_ms_=now_ms()+2000;reply=board_config_line();
            }
        } else reply="ERR bypass_syntax\n";
    }
    return reply_line(client,reply);
}
}
