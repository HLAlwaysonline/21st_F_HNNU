#include "vision_debug_server.hpp"
#include "vision_lookahead.hpp"

#include <arpa/inet.h>
#include <poll.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <fstream>
#include <cstdio>
#include <cmath>
#include <sstream>
#include <utility>

namespace vision
{
namespace
{
constexpr int kPort = 8091;
std::uint64_t monotonic_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// A response has one total deadline; never leave a partial line on a live session.
bool send_line(int fd, const std::string& value)
    {
        std::size_t offset = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (offset < value.size())
        {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now()).count();
            if (remaining <= 0) return false;
            const ssize_t count = send(fd, value.data() + offset,
                                    value.size() - offset, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            {
                pollfd event{fd, POLLOUT, 0};
                const int ready = poll(&event, 1, static_cast<int>(remaining));
                if (ready < 0 && errno == EINTR) continue;
                if (ready <= 0 || !(event.revents & POLLOUT)) return false;
                continue;
            }
            if (count <= 0) return false;
            offset += static_cast<std::size_t>(count);
        }
        return true;
    }

} // namespace
//========视觉诊断和参数调试服务器=========
DebugServer::DebugServer(std::atomic<bool>& app_running, std::string config_path,
                         std::function<cruise::MotorState()> motor_read,cruise::RingDriveCommand ring_drive,cruise::RingDriveCommand board_drive)
    : config_path_(std::move(config_path)), motor_read_(std::move(motor_read)),ring_drive_(std::move(ring_drive)),board_drive_(std::move(board_drive)),
      app_running_(app_running), config_(camera_debug_config())
{
    if (config_path_.empty())
    {
        char executable[4096];
        const auto count = readlink("/proc/self/exe", executable, sizeof(executable));
        if (count > 0 && count < static_cast<ssize_t>(sizeof(executable)))
        {
            const std::string path(executable, static_cast<std::size_t>(count));
            config_path_ = path.substr(0, path.find_last_of('/')) + "/vision_params.conf";
        }
    }
    adaptive_lookahead_config(config_);
    DebugConfig saved;
    std::ifstream file(config_path_);
    std::string tag, extra;
    int version = 0, automatic = -1;
    if (file >> tag >> version >> saved.threshold >> automatic >> saved.bottom_skip >> saved.min_width
             >> saved.max_shift >> saved.lookahead >> saved.cross_expand >> saved.ring_expand >> saved.stable_limit)
    {
        saved.auto_threshold = automatic == 1;
        if (tag == "VISION_PARAMS" && (version == 3 || version == 4 || version == 5) && (automatic == 0 || automatic == 1) &&
            !(file >> extra) && valid_debug_config(saved, kCameraHeight) &&
            (version != 4 || saved.lookahead == kCameraHeight - 1 - saved.bottom_skip - 55) &&
            (version != 5 || saved.lookahead == kCameraHeight - 1 - saved.bottom_skip - kLookaheadNearY) &&
            adaptive_lookahead_config(saved)) config_ = saved;
    }
    applied_config_ = config_;
}

bool DebugServer::save_config(const DebugConfig& c)
{
    if (config_path_.empty()) return false;
    std::ostringstream out;
    out << "VISION_PARAMS 5 " << c.threshold << ' ' << int(c.auto_threshold) << ' '
        << c.bottom_skip << ' ' << c.min_width << ' ' << c.max_shift << ' ' << c.lookahead << ' '
        << c.cross_expand << ' ' << c.ring_expand << ' ' << c.stable_limit << '\n';
    const auto data = out.str(), temp = config_path_ + ".tmp";
    const int fd = open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    std::size_t offset = 0;
    while (offset < data.size())
    {
        const auto count = write(fd, data.data() + offset, data.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        offset += static_cast<std::size_t>(count);
    }
    const bool flushed = offset == data.size() && fsync(fd) == 0;
    const int closed = close(fd);
    if (!flushed || closed || rename(temp.c_str(), config_path_.c_str()))
    { unlink(temp.c_str()); return false; }
    const auto slash = config_path_.find_last_of('/');
    const auto parent = slash == std::string::npos ? "." : slash == 0 ? "/" : config_path_.substr(0, slash);
    const int directory = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0) return false;
    const bool durable = fsync(directory) == 0;
    close(directory);
    return durable;
}

//========析构时停止服务线程=========
DebugServer::~DebugServer()
    {
        stop_.store(true);
        if (worker_.joinable()) worker_.join();
        if (listener_ >= 0) close(listener_);
    }
//========启动服务线程=========
bool DebugServer::start()
    {
        listener_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (listener_ < 0) return false;
        int reuse = 1;
        setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(kPort);
        if (bind(listener_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0 ||
            listen(listener_, 2) < 0)
        {
            close(listener_);
            listener_ = -1;
            return false;
        }
        worker_ = std::thread(&DebugServer::serve, this);
        return true;
    }
//========获取当前调试参数=========
DebugConfig DebugServer::config() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return config_;
    }
DebugServer::CameraStatus DebugServer::camera_status() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return camera_;
}
void DebugServer::publish_camera(unsigned sequence, int requested, double actual, bool success)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (sequence != camera_.sequence) return;
    camera_.requested = requested;
    camera_.actual_x1000 = std::isfinite(actual) && actual > 0 && actual <= 1000 ?
        static_cast<int>(std::lround(actual * 1000)) : 0;
    camera_.state = success && camera_.actual_x1000 > 0 ? 2 : 3;
}
//========发布最新诊断结果=========
void DebugServer::publish(const ElementDiagnostic& result,
                          const VisionResult& path, const DebugConfig& applied)
    {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = result;
    latest_path_ = path;
    applied_config_ = applied;
    }

DebugServer::RingRequest DebugServer::ring_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    if(ring_.active && monotonic_ms()>=ring_until_ms_) {
        if(ring_drive_)ring_drive_(cruise::RingDriveAction::Close);
        ring_.active=ring_driving_=false;ring_result_.clear();ring_control_path_={};
    }
    return ring_;
}
void DebugServer::close_ring() {
    std::lock_guard<std::mutex> lock(mutex_);
    if(ring_.active && ring_drive_)ring_drive_(cruise::RingDriveAction::Close);
    ring_.active=ring_driving_=false;ring_result_.clear();ring_control_path_={};ring_drive_reason_="stopped";
}
VisionResult DebugServer::ring_path(const RingDebugFrame& frame,unsigned revision) {
    std::lock_guard<std::mutex> lock(mutex_);
    VisionResult path;path.ring_debug=true;
    if(ring_.active && ring_.revision==revision && monotonic_ms()<ring_until_ms_)
        path=frame.result.guidance.result;
    path.ring_debug=true;ring_control_path_=path;return path;
}
std::string DebugServer::ring_drive_json() const {
    const auto motor=motor_read_?motor_read_():cruise::MotorState{};
    std::ostringstream s;s<<"{\"supported\":"<<(ring_drive_?"true":"false")
        <<",\"running\":"<<(motor.ring_cruise?"true":"false")
        <<",\"powered\":"<<(motor.powered?"true":"false")
        <<",\"speed_mps\":"<<motor.target_mps<<",\"reason\":\""<<ring_drive_reason_
        <<"\",\"left_pwm\":"<<motor.left_pwm<<",\"right_pwm\":"<<motor.right_pwm<<'}';return s.str();
}
void DebugServer::publish_ring(const RingDebugFrame& frame,unsigned revision) {
    auto data=ring_debug_json(frame);
    std::lock_guard<std::mutex> lock(mutex_);
    if(!ring_.active || ring_.revision!=revision) return;
    data.pop_back();
    ring_result_="RING 2 "+data+",\"revision\":"+std::to_string(revision)+",\"values\":"+
        ring_tuning_json(ring_.tuning)+",\"scan\":["+std::to_string(ring_.config.bottom_skip)+','+
        std::to_string(ring_.config.min_width)+','+std::to_string(ring_.config.max_shift)+"],\"drive\":"+ring_drive_json()+"}\n";
}
// 调用者持锁；配置确认只代表已接收，RING结果的revision才代表采集线程实际应用。
std::string DebugServer::ring_config_line() const {
    return "RING_CONFIG 2 {\"revision\":"+std::to_string(ring_.revision)+",\"values\":"+
        ring_tuning_json(ring_.tuning)+",\"defaults\":"+ring_tuning_json(RingPatchTuning{})+
        ",\"scan\":["+std::to_string(ring_.config.bottom_skip)+','+std::to_string(ring_.config.min_width)+','+
        std::to_string(ring_.config.max_shift)+"],\"drive\":"+ring_drive_json()+"}\n";
}
bool DebugServer::ring_command(int client,const std::string& line) {
    if(line=="RING_OPEN")close_board();
    if(line=="RING_CLOSE") {close_ring();close_board();return send_line(client,"RING_CLOSED 2\n");}
    ring_request(); // 网络线程也回收过期所有权，不依赖摄像头继续采集。
    if(motor_read_) {
        const auto motor=motor_read_();const auto mode=motor.mode;
        if(!motor.ring_cruise && mode!=cruise::MotorMode::Stopped && mode!=cruise::MotorMode::Manual) {
            close_ring();close_board();return send_line(client,"ERR ring_autonomous\n");
        }
    }
    std::string reply;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if(line=="RING_OPEN") {
            if(ring_drive_ && ring_.active)ring_drive_(cruise::RingDriveAction::Close);
            const char* error=ring_drive_?ring_drive_(cruise::RingDriveAction::Open):nullptr;
            ring_driving_=false;ring_drive_reason_="stopped";
            if(error)reply=std::string("ERR ")+error+'\n';
            else {
                ring_.active=true;++ring_.revision;ring_.config=config_;ring_.tuning={};ring_result_.clear();ring_control_path_={};
                ring_until_ms_=monotonic_ms()+2000;reply=ring_config_line();
            }
        } else if(!ring_.active || monotonic_ms()>=ring_until_ms_) {
            ring_.active=false;ring_result_.clear();ring_control_path_={};reply="ERR ring_inactive\n";
        } else if(line=="RING_CRUISE 1" || line=="RING_CRUISE 0") {
            const bool start=line=="RING_CRUISE 1";
            const auto now=monotonic_ms();
            const bool current=ring_control_path_.valid && ring_control_path_.target_found &&
                ring_control_path_.source!=PathSource::TrendPrediction && ring_control_path_.timestamp_ms<=now &&
                now-ring_control_path_.timestamp_ms<=100;
            const char* error=!ring_drive_?"unsupported":start && !current?"vision":
                ring_drive_(start?cruise::RingDriveAction::Start:cruise::RingDriveAction::Stop);
            if(error && ring_driving_ && ring_drive_)ring_drive_(cruise::RingDriveAction::Stop);
            ring_driving_=start && !error;ring_drive_reason_=error?error:start?"running":"stopped";
            ring_until_ms_=monotonic_ms()+2000;
            reply="RING_DRIVE 1 "+ring_drive_json()+'\n';
        } else if(line=="RING_GET") {
            ring_until_ms_=monotonic_ms()+2000;
            if(ring_driving_) {
                if(const char* error=ring_drive_(cruise::RingDriveAction::Keep)) {
                    ring_drive_(cruise::RingDriveAction::Stop);ring_driving_=false;ring_drive_reason_=error;
                }
            }
            reply=ring_result_.empty()?"RING_WAIT 2\n":ring_result_;
            if(!ring_result_.empty()) {
                const auto pos=reply.rfind(",\"drive\":");
                reply.erase(pos);reply+=",\"drive\":"+ring_drive_json()+"}\n";
            }
        } else if(line.compare(0,11,"RING_SET 2 ")==0) {
            auto candidate=ring_;
            std::istringstream in(line.substr(11));std::string extra;bool valid=true;
            valid=bool(in>>candidate.config.bottom_skip>>candidate.config.min_width>>candidate.config.max_shift);
            valid=valid && candidate.config.bottom_skip>=0 && candidate.config.bottom_skip<=64 &&
                candidate.config.min_width>=1 && candidate.config.min_width<=160 &&
                candidate.config.max_shift>=1 && candidate.config.max_shift<=160;
            if(valid) {
                candidate.config.lookahead=kCameraHeight-1-candidate.config.bottom_skip-kRingLookaheadNearY;
                valid=valid_debug_config(candidate.config,kCameraHeight);
            }
            for(auto key:ring_tuning_keys()) {
                int value=0;
                if(!(in>>value) || !set_ring_tuning_parameter(candidate.tuning,key,value)) valid=false;
            }
            if(in>>extra) valid=false;
            if(!valid) reply="ERR ring_range\n";
            else if(ring_driving_) reply="ERR ring_running\n";
            else {
                ring_=candidate;++ring_.revision;ring_result_.clear();ring_control_path_={};ring_until_ms_=monotonic_ms()+2000;
                reply=ring_config_line();
            }
        } else if(line.compare(0,9,"RING_SET ")==0) reply="ERR ring_version\n";
        else reply="ERR ring_syntax\n";
    }
    return send_line(client,reply);
}
//========发送当前状态给客户端=========
MainBypassConfig DebugServer::main_bypass_config() const {
    std::lock_guard<std::mutex> lock(mutex_);return main_bypass_;
}
void DebugServer::publish_main_bypass(const MainBypassResult& result) {
    std::lock_guard<std::mutex> lock(mutex_);main_bypass_result_=result;
}
std::string DebugServer::main_bypass_line() const {
    MainBypassConfig c;MainBypassResult r;
    {std::lock_guard<std::mutex> lock(mutex_);c=main_bypass_;r=main_bypass_result_;}
    const auto m=motor_read_?motor_read_():cruise::MotorState{};
    std::ostringstream s;
    s<<"MAIN_BYPASS 1 {\"enabled\":"<<(c.enabled?"true":"false")<<",\"right\":"<<(c.right?"true":"false")
     <<",\"revision\":"<<c.revision<<",\"speed_mps\":"<<c.pattern.speed_mps<<",\"near_y\":"<<c.near_y
     <<",\"accel_mps2\":"<<c.pattern.accel_mps2<<",\"decel_mps2\":"<<c.pattern.decel_mps2
     <<",\"stage\":"<<int(r.stage)<<",\"reason\":\""<<r.reason
     <<"\",\"board_ms\":"<<monotonic_ms()<<",\"control_age_ms\":"<<m.control_age_ms
     <<",\"mode\":"<<int(m.mode)<<",\"powered\":"<<(m.powered?"true":"false")
     <<",\"target_mps\":"<<m.target_mps<<",\"left_target_mps\":"<<m.left_target_mps
     <<",\"right_target_mps\":"<<m.right_target_mps<<",\"left_mps\":"<<m.left_mps<<",\"right_mps\":"<<m.right_mps
     <<",\"left_pwm\":"<<m.left_pwm<<",\"right_pwm\":"<<m.right_pwm
     <<",\"left_limit\":"<<m.left_limit<<",\"right_limit\":"<<m.right_limit
     <<",\"yaw_valid\":"<<(m.yaw_valid?"true":"false")<<",\"target_yaw_dps\":"<<m.target_yaw_dps
     <<",\"measured_yaw_dps\":"<<m.measured_yaw_dps<<",\"route_token\":"<<m.route.token
     <<",\"route_stage\":"<<int(m.route.stage)<<",\"point\":"<<r.target
     <<",\"distance_mm\":"<<m.route.distance_mm<<",\"cross_track_mm\":"<<m.route.cross_track_mm
     <<",\"allow_black\":"<<(m.route.allow_black?"true":"false")<<",\"route_reason\":\""<<m.route.reason<<"\",\"points_image\":[";
    for(int i=0;i<4;++i) {if(i)s<<',';s<<'['<<(r.projected[i]?r.points[i].x:0)<<','<<(r.projected[i]?r.points[i].y:0)<<','<<(r.projected[i]?1:0)<<']';}
    s<<"]}\n";
    return s.str();
}
bool DebugServer::main_bypass_command(int client,const std::string& line) {
    MainBypassConfig c;std::string extra;int enabled=-1,right=-1;
    std::istringstream in(line);std::string tag;int version=0;
    bool valid=bool(in>>tag>>version>>enabled>>right>>c.near_y>>c.pattern.speed_mps>>c.pattern.accel_mps2>>c.pattern.decel_mps2);
    for(int i=1;i<4;++i)valid=valid && bool(in>>c.pattern.points[i].x>>c.pattern.points[i].y);
    c.enabled=enabled==1;c.right=right==1;
    if(c.enabled && c.right)return send_line(client,"ERR main_bypass_left_only\n");
    if(!valid || tag!="MAIN_BYPASS_SET" || version!=1 || (in>>extra) || (enabled!=0 && enabled!=1) ||
        (right!=0 && right!=1) || !valid_main_bypass_config(c))return send_line(client,"ERR main_bypass_range\n");
    const auto m=motor_read_?motor_read_():cruise::MotorState{};
    if(!motor_read_ || m.mode!=cruise::MotorMode::Stopped || m.left_pwm || m.right_pwm || m.control_age_ms>20)
        return send_line(client,"ERR main_bypass_stopped_required\n");
    {std::lock_guard<std::mutex> lock(mutex_);
        if(board_.active || ring_.active)return send_line(client,"ERR main_bypass_debug_busy\n");
        c.revision=main_bypass_.revision+1;main_bypass_=c;main_bypass_result_={};}
    return send_line(client,main_bypass_line());
}
bool DebugServer::send_state(int client)
    {
    DebugConfig c;
    ElementDiagnostic d;
    VisionResult path;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            c = latest_.frame ? applied_config_ : config_;
        d = latest_;
        path = latest_path_;
        }
        std::ostringstream out;
        out << "STATE 5 " << d.frame << ' ' << d.threshold_used << ' '
            << d.start_y << ' ' << d.start_left << ' ' << d.start_right << ' '
            << d.target_y << ' ' << d.target_left << ' ' << d.target_right << ' '
            << d.valid_rows << ' ' << d.left_expand << ' ' << d.right_expand << ' '
            << d.candidate << ' ' << c.threshold << ' ' << int(c.auto_threshold) << ' '
            << c.bottom_skip << ' ' << c.min_width << ' ' << c.max_shift << ' '
            << c.lookahead << ' ' << c.cross_expand << ' ' << c.ring_expand << ' '
            << c.stable_limit << '\n';
    std::ostringstream path_out;
    path_out << "PATH 5 " << path.frame << ' ' << path.timestamp_ms << ' '
             << int(path.valid) << ' ' << path.target_y << ' '
             << path.center_x2 << ' ' << path.deviation_x2 << ' '
             << path.road_width << ' ' << path.valid_rows << '\n';
        const auto& usage = system_monitor_.latest();
        std::ostringstream system_out;
        system_out << "SYSTEM 1 " << usage.timestamp_ms << ' ' << usage.cpu_x100 << ' '
                   << usage.memory_used_kib << ' ' << usage.memory_total_kib << '\n';
        const auto camera = camera_status();
        std::ostringstream extra;
        extra << "CAMERA 1 " << camera.sequence << ' ' << camera.requested << ' '
              << camera.actual_x1000 << ' ' << camera.state << '\n';
        if (motor_read_)
        {
            const auto motor = motor_read_(); // 只复制板端快照，不在诊断线程运行闭环。
            extra << "MOTION 1 " << motor.age_ms << ' ' << int(motor.powered) << ' '
                  << static_cast<int>(motor.mode) << ' '
                  << std::lround(motor.left_target_mps * 1000) << ' '
                  << std::lround(motor.right_target_mps * 1000) << ' '
                  << std::lround(motor.left_mps * 1000) << ' '
                  << std::lround(motor.right_mps * 1000) << ' '
                  << motor.left_pwm << ' ' << motor.right_pwm << '\n';
        }
        return send_line(client, out.str() + path_out.str() + system_out.str() + extra.str()+main_bypass_line());
    }
//========处理客户端命令=========
bool DebugServer::command(int client, const std::string& line)
    {
        if (line == "GET") return send_state(client);
        if (line.compare(0,12,"MAIN_BYPASS_")==0)return main_bypass_command(client,line);
        if((line=="BYPASS_OPEN" || line=="RING_OPEN") && main_bypass_config().enabled)
            return send_line(client,"ERR main_bypass_enabled\n");
        if (line.compare(0,7,"BYPASS_")==0) return board_command(client,line);
        if (line.compare(0,5,"RING_")==0) return ring_command(client,line);
        if (line.compare(0, 11, "CAMERA_FPS ") == 0)
        {
            std::istringstream request(line.substr(11));
            int fps = 0;
            std::string trailing;
            if (!(request >> fps) || (request >> trailing) || fps < 1 || fps > 180)
                return send_line(client, "ERR camera_range\n");
            if (motor_read_ && motor_read_().mode != cruise::MotorMode::Stopped)
                return send_line(client, "ERR camera_moving\n");
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (camera_.state != 1)
                {
                    ++camera_.sequence;
                    camera_.requested = fps;
                    camera_.state = 1;
                }
            }
            return send_state(client); // 排队不等于已生效，由采集线程执行并回报。
        }
        std::istringstream input(line);
        std::string verb, extra;
        DebugConfig c;
        int automatic = -1;
        if (!(input >> verb) || (verb != "SET5" && verb != "SAVE5") ||
            !(input >> c.threshold >> automatic >> c.bottom_skip >> c.min_width
                    >> c.max_shift >> c.lookahead >> c.cross_expand
                    >> c.ring_expand >> c.stable_limit) ||
            (input >> extra) || (automatic != 0 && automatic != 1))
        {
            return send_line(client, "ERR syntax\n");
        }
        c.auto_threshold = automatic == 1;
        if (c.lookahead != kCameraHeight - 1 - c.bottom_skip - kLookaheadNearY ||
            !valid_debug_config(c,kCameraHeight))
        {
            return send_line(client, "ERR range\n");
        }
        if (verb == "SAVE5" && !save_config(c)) return send_line(client, "ERR persist\n");
        {
            std::lock_guard<std::mutex> lock(mutex_);
            config_ = c;
        }
        if (verb == "SAVE5")
        {
            std::ostringstream reply;
            reply << "SAVED 5 " << c.threshold << ' ' << automatic << ' ' << c.bottom_skip << ' '
                  << c.min_width << ' ' << c.max_shift << ' ' << c.lookahead << ' '
                  << c.cross_expand << ' ' << c.ring_expand << ' ' << c.stable_limit << '\n';
            if (!send_line(client, reply.str())) return false;
        }
        return send_state(client);
    }
//========服务线程主循环=========
void DebugServer::serve()
    {
        int client = -1;
        std::string incoming;
        std::uint64_t next_system_sample = 0;
        while (!stop_.load() && app_running_.load())
        {
            const auto now_ms = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            if (now_ms >= next_system_sample)
            {
                system_monitor_.sample(now_ms);
                next_system_sample = now_ms + 1000;
            }
            pollfd sockets[2] = {{listener_, POLLIN, 0}, {client, POLLIN, 0}};
            const int count = poll(sockets, 2, 100);
            if (count < 0)
            {
                if (errno == EINTR) continue;
                break;
            }
            if (sockets[0].revents & POLLIN)
            {
                const int next = accept(listener_, nullptr, nullptr);
                if (next >= 0)
                {
                    close_ring();close_board(); // 新连接不继承旧窗口的调试所有权。
                    if (client >= 0) close(client);
                    client = next;
                    incoming.clear();
                    if (!send_line(client, "BOARDVISION 5\n"))
                    {
                        close(client);
                        client = -1;
                    }
                    // poll 中的第二个描述符仍是旧连接，下一轮再读新连接。
                    continue;
                }
            }
            ring_request();board_request();
            if (client < 0) continue;
            if (sockets[1].revents & (POLLERR | POLLHUP | POLLNVAL))
            {
                close_ring();close_board();
                close(client);
                client = -1;
                incoming.clear();
                continue;
            }
            if (sockets[1].revents & POLLIN)
            {
                char buffer[256];
                const ssize_t got = recv(client, buffer, sizeof(buffer), 0);
                if (got <= 0)
                {
                    close_ring();close_board();
                    close(client);
                    client = -1;
                    incoming.clear();
                    continue;
                }
                incoming.append(buffer, static_cast<std::size_t>(got));
                if (incoming.size() > 512)
                {
                    close_ring();close_board();
                    send_line(client, "ERR length\n");
                    close(client);
                    client = -1;
                    incoming.clear();
                    continue;
                }
                for (std::size_t pos; (pos = incoming.find('\n')) != std::string::npos;)
                {
                    std::string line = incoming.substr(0, pos);
                    incoming.erase(0, pos + 1);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (!command(client, line))
                    {
                        close_ring();close_board();
                        close(client);
                        client = -1;
                        incoming.clear();
                        break;
                    }
                }
            }
        }
        if (client >= 0) close(client);
        close_ring();close_board();
    }
} 
