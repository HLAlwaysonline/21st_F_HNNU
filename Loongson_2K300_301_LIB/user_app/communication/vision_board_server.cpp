#include "vision_debug_server.hpp"
#include <chrono>
#include <sstream>
#include <sys/socket.h>
#include <cerrno>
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
    board_.active=board_driving_=false;board_control_path_={};board_result_.clear();board_drive_reason_="stopped";
}
VisionResult DebugServer::board_path(const BoardLiveFrame& frame,unsigned revision) {
    std::lock_guard<std::mutex> lock(mutex_);VisionResult path;
    if(board_.active && !board_.tuning.plan_mode && board_.revision==revision && now_ms()<board_until_ms_)path=frame.path.result;
    path.board_debug=true;board_control_path_=path;return path;
}
std::string DebugServer::board_drive_json() const {
    const auto motor=motor_read_?motor_read_():cruise::MotorState{};std::ostringstream s;
    s<<"{\"supported\":"<<(board_drive_?"true":"false")<<",\"running\":"<<(motor.board_cruise?"true":"false")
     <<",\"powered\":"<<(motor.powered?"true":"false")<<",\"speed_mps\":"<<motor.target_mps
     <<",\"reason\":\""<<board_drive_reason_<<"\",\"left_pwm\":"<<motor.left_pwm<<",\"right_pwm\":"<<motor.right_pwm
     <<",\"yaw_valid\":"<<(motor.yaw_valid?"true":"false")<<",\"yaw_dps\":"<<motor.measured_yaw_dps
     <<",\"left_mps\":"<<motor.left_mps<<",\"right_mps\":"<<motor.right_mps
     <<",\"control_age_ms\":"<<motor.control_age_ms<<'}';return s.str();
}
std::string DebugServer::board_config_line() const {
    return "BYPASS_CONFIG 2 {\"revision\":"+std::to_string(board_.revision)+",\"values\":"+
        board_live_values(board_.tuning)+",\"drive\":"+board_drive_json()+"}\n";
}
void DebugServer::publish_board(const BoardLiveFrame& frame,unsigned revision) {
    auto text=board_live_json(frame);text.pop_back();std::lock_guard<std::mutex> lock(mutex_);
    if(!board_.active || board_.revision!=revision)return;
    board_result_="BYPASS 2 "+text+",\"revision\":"+std::to_string(revision)+",\"values\":"+
        board_live_values(board_.tuning)+",\"drive\":"+board_drive_json()+"}\n";
}
bool DebugServer::board_command(int client,const std::string& line) {
    if(line=="BYPASS_CLOSE") {close_board();return reply_line(client,"BYPASS_CLOSED 2\n");}
    if(line=="BYPASS_OPEN")close_ring();
    board_request();
    std::string reply;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if(line=="BYPASS_OPEN") {
            if(board_.active && board_drive_)board_drive_(cruise::RingDriveAction::Close);
            const auto error=board_drive_?board_drive_(cruise::RingDriveAction::Open):nullptr;
            board_driving_=false;board_result_.clear();board_control_path_={};board_drive_reason_="stopped";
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
            const bool valid=!board_.tuning.plan_mode && p.valid && p.target_found && p.board_debug && !p.ring_debug &&
                p.source!=PathSource::TrendPrediction && p.timestamp_ms<=now && now-p.timestamp_ms<=100;
            const char* error=!board_drive_?"unsupported":start&&!valid?"vision":
                board_drive_(start?cruise::RingDriveAction::Start:cruise::RingDriveAction::Stop);
            if(error && board_driving_ && board_drive_)board_drive_(cruise::RingDriveAction::Stop);
            board_driving_=start&&!error;board_drive_reason_=error?error:start?"running":"stopped";
            board_until_ms_=now+2000;reply="BYPASS_DRIVE 2 "+board_drive_json()+"\n";
        } else if(line=="BYPASS_GET") {
            board_until_ms_=now_ms()+2000;
            if(board_driving_ && board_drive_) {
                if(const auto error=board_drive_(cruise::RingDriveAction::Keep)) {
                    board_drive_(cruise::RingDriveAction::Stop);board_driving_=false;board_drive_reason_=error;
                }
            }
            if(board_result_.empty())reply="BYPASS_WAIT 2\n";
            else {
                reply=board_result_;reply.erase(reply.rfind(",\"drive\":"));reply+=",\"drive\":"+board_drive_json()+"}\n";
            }
        } else if(line.compare(0,13,"BYPASS_SET 2 ")==0) {
            auto candidate=board_.tuning;auto& s=candidate.stages;int right=-1;std::string extra;
            std::istringstream in(line.substr(13));
            const bool valid=bool(in>>s.near_y>>s.side_pixels>>s.side_y>>s.lost_ms>>s.recover_ms>>
                candidate.vehicle_width_mm>>candidate.margin_mm>>candidate.plan.angle_deg>>candidate.plan.out_cm>>
                candidate.plan.pass_cm>>candidate.plan.return_cm>>right>>candidate.plan_mode) &&
                !(in>>extra) && (right==0 || right==1);
            candidate.direction=right==1?BoardDirection::Right:BoardDirection::Left;
            if(!valid || !valid_board_live_tuning(candidate))reply="ERR bypass_range\n";
            else if(board_driving_)reply="ERR bypass_running\n";
            else {
                board_.tuning=candidate;++board_.revision;board_result_.clear();board_control_path_={};
                board_until_ms_=now_ms()+2000;reply=board_config_line();
            }
        } else reply="ERR bypass_syntax\n";
    }
    return reply_line(client,reply);
}
}
