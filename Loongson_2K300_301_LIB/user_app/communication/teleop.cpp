#include "teleop.hpp"
#include "cruise_settings.hpp"
#include "board_config.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

#ifndef TELEOP_TEST_BUILD
#include "motor_output.hpp"
#include "esc_pwm.hpp"
#include "lq_signal_handle.hpp"
#include "vision.hpp"
#endif

namespace teleop
{
namespace
{
constexpr int kPort = 8090;
constexpr int kMaxPwm = board::kMotorPwmMax;
constexpr int kCommandTimeoutMs = 300;
constexpr int kCameraTimeoutMs = 1000;
constexpr std::size_t kMaxBuffer = 1024;
// Reclaim dead TCP owners without allowing a second controller to take over.
// These transport timeouts do not change the 300 ms motor watchdog.
bool configure_control_socket(int fd)
    {
        const int yes = 1, idle = 3, interval = 1, probes = 3, unacked_ms = 5000;
        return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes)) == 0 &&
               setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes)) == 0 &&
               setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle)) == 0 &&
               setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval)) == 0 &&
               setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes)) == 0 &&
               setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &unacked_ms, sizeof(unacked_ms)) == 0;
    }
//========获取当前时间的毫秒数=========
std::int64_t now_ms()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
//========设置文件描述符为非阻塞模式=========
bool nonblocking(int fd)
    {
        const int flags = fcntl(fd, F_GETFL, 0);
        return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
    }
//========设置文件描述符为关闭时关闭=========
int make_listener(std::uint16_t port, std::uint32_t bind_address = INADDR_ANY)
    {
        const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) return -1;
        int reuse = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(bind_address);
        address.sin_port = htons(port);
        if (!nonblocking(fd) ||
            bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0 ||
            listen(fd, 4) < 0)
        {
            close(fd);
            return -1;
        }
        return fd;
    }
//=======检查字符串是否为正整数序列=========
bool parse_sequence(const std::string& token, std::uint64_t& value)
    {
        if (token.empty()) return false;
        value = 0;
        for (char c : token)
        {
            if (c < '0' || c > '9') return false;
            const unsigned digit = static_cast<unsigned>(c - '0');
            if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                return false;
            value = value * 10 + digit;
        }
        return value != 0;
    }

// 有符号范围整数，复用于KP、测试角速度和轮速；序号、PWM幅值和KD规则不变。
bool parse_kp(const std::string& token, int& value, unsigned maximum = 15000)
{
    if (token.empty()) return false;
    const bool negative = token.front() == '-';
    const auto digits = negative ? token.substr(1) : token;
    std::uint64_t magnitude = 0;
    if ((digits != "0" && !parse_sequence(digits, magnitude)) || magnitude > maximum) return false;
    value = negative ? -static_cast<int>(magnitude) : static_cast<int>(magnitude);
    return true;
}

// 不接触硬件的协议和看门狗；测试用回调记录输出。
class ControlServer
    {
    public:
        ControlServer(int listener, std::atomic<bool>& running,
                    const std::atomic<std::int64_t>& camera_frame,
                    std::function<void(int, int)> output, CruiseCommand cruise = {}, bool drive = false,
                    MotorRead read_motor = {}, SettingsRead read_settings = {}, SettingsWrite write_settings = {},
                    EscPwmControl esc = {}, cruise::ProfileAccess profiles = {}, std::function<bool()> local_start = {})
            : listener_(listener), running_(running), camera_frame_(camera_frame),
            output_(std::move(output)), cruise_(std::move(cruise)), drive_(drive), read_motor_(std::move(read_motor)),
            read_settings_(std::move(read_settings)), write_settings_(std::move(write_settings)), esc_(std::move(esc)),
            profiles_(std::move(profiles)), local_start_(std::move(local_start)) {}

        ~ControlServer() { neutral(); disconnect(); }

        void run()
        {
            if (output_) output_(0, 0);
            while (running_.load())
            {
                if (local_start_ && local_start_() && !armed_ && !cruise_active_ && !stopping_ && profiles_.read)
                {
                    const auto p = profiles_.read();
                    if (cruise::profile_valid(p.current))
                    {
                        const bool pressure = p.current.extra[1] != 0;
                        if (esc_.write && esc_.write(pressure, p.current.extra[2]))
                        {
                            ControlRequest request(CruiseAction::Arm); request.use_saved = true;
                            request.settings_revision = p.revision;
                            start_cruise(request, "SCHEDULE_ARMED 2 " + cruise::settings_values(p.current.control) + "\n");
                        }
                    }
                }
                check_watchdogs();
                if (client_ < 0) outgoing_.clear(); // 车机本地启动没有观察连接，不积压回复。
                pollfd sockets[2] = {{listener_, POLLIN, 0},
                    {client_, static_cast<short>(POLLIN | (outgoing_.empty() ? 0 : POLLOUT)), 0}};
                const int result = poll(sockets, 2, 20);
                if (result < 0)
                {
                    if (errno == EINTR) continue;
                    break;
                }
                if (!running_.load()) break;
                check_watchdogs();
                if (sockets[0].revents & (POLLERR | POLLHUP | POLLNVAL)) break;
                if (sockets[0].revents & POLLIN) accept_client();
                if (client_ < 0) continue;
                if (sockets[1].revents & (POLLERR | POLLHUP | POLLNVAL))
                {
                    disconnect();
                    continue;
                }
                if (sockets[1].revents & POLLIN) receive();
                flush();
            }
            neutral(); // 程序退出仍强制停车，只有观察连接断开可继续巡航。
            disconnect();
        }

    private:
        std::string esc_status() const
        {
            const auto state = esc_.read();
            return "ESC_PWM " + std::to_string(board::kEscPwmFrequencyHz) + " " +
                std::to_string(board::kEscPwmDutyMin) + " " + std::to_string(board::kEscPwmDutyMax) +
                " " + std::to_string(board::kEscPwmDutyStart) + " " + std::to_string(state.enabled) +
                " " + std::to_string(state.duty) + "\n";
        }

        void reset_esc()
        {
            if (esc_.read && esc_.write)
            {
                esc_.write(false, board::kEscPwmDutyStart);
                if (client_ >= 0) outgoing_ += esc_status();
            }
        }

        bool camera_ready() const
        {
            const auto frame = camera_frame_.load();
            return frame > 0 && now_ms() - frame < kCameraTimeoutMs;
        }

        void neutral(bool keep_pressure = false)
        {
            pressure_wait_ = stopping_ = false;
            cruise_reply_.clear();
            if (!keep_pressure) reset_esc();
            if (cruise_) cruise_(ControlRequest(CruiseAction::Stop));
            if (output_) output_(0, 0);
            armed_ = false;
            cruise_active_ = false;
            test_active_ = false;
            angle_active_ = false;
        }

        void finish_cruise_start(const ControlRequest& request, const std::string& reply)
        {
            pressure_wait_ = false;
            const char* reason = camera_ready() ? cruise_(request) : "camera_unavailable";
            if (reason)
            {
                neutral();
                stopped_reason_ = reason;
                outgoing_ += std::string("STOPPED ") + reason + "\n";
                return;
            }
            armed_ = cruise_active_ = true;
            stopped_reason_ = nullptr;
            last_command_ms_ = now_ms();
            outgoing_ += reply;
        }

        void start_cruise(const ControlRequest& request, const std::string& reply)
        {
            if (esc_.read && esc_.write && esc_.read().enabled)
            {
                pending_cruise_ = request;
                cruise_reply_ = reply;
                pressure_ready_ms_ = now_ms() + board::kPressureLeadTimeMs;
                pressure_wait_ = armed_ = true; // 占用控制权；尚未调用底盘ARM。
                stopped_reason_ = nullptr;
                outgoing_ += "CRUISE_WAIT_PRESSURE " + std::to_string(board::kPressureLeadTimeMs) + "\n";
            }
            else finish_cruise_start(request, reply);
        }

        void disconnect()
        {
            if (!cruise_active_ && !stopping_) neutral();
            else if (!stopping_) reset_esc(); // 电调独立回默认值，不改变自主巡航的断连规则。
            if (client_ >= 0) close(client_);
            client_ = -1;
            incoming_.clear();
            outgoing_.clear();
            last_sequence_ = 0;
            stopped_reason_ = nullptr;
        }

        void fail(const char* reason)
        {
            if (!cruise_active_ && !stopping_) neutral();
            const std::string message = std::string("ERROR ") + reason + "\n";
            // 非阻塞回告错误并断开；自主巡航的观察连接错误不改变底盘运行。
            if (client_ >= 0) send(client_, message.data(), message.size(), MSG_NOSIGNAL);
            disconnect();
        }

        void check_watchdogs()
        {
            if (stopping_)
            {
                const char* reason = cruise_(ControlRequest(CruiseAction::Check));
                if (reason || read_motor_().mode == cruise::MotorMode::Stopped)
                {
                    neutral(); // 停稳/失败后释放显示并撤销车轮输出，负压已在制动前关闭。
                    stopped_reason_ = reason ? reason : "disarmed";
                    outgoing_ += reason ? std::string("STOPPED ") + reason + "\n" : "DISARMED\n";
                }
                return;
            }
            if (pressure_wait_)
            {
                if (now_ms() < pressure_ready_ms_) return;
                const auto request = pending_cruise_;
                const auto reply = cruise_reply_;
                finish_cruise_start(request, reply); // 此时才检查最新视觉/IMU/控制状态并启用电机。
            }
            if (!armed_) return;
            const char* reason = nullptr;
            if (!cruise_active_ && !test_active_ && !camera_ready()) reason = "camera";
            else if (!cruise_active_ && now_ms() - last_command_ms_ >= kCommandTimeoutMs) reason = "timeout";
            else if (cruise_) reason = cruise_(ControlRequest(CruiseAction::Check));
            if (reason)
            {
                neutral();
                // 保留TCP中的半行，避免迟到的后半行被误判为畸形命令。
                stopped_reason_ = reason;
                outgoing_ += std::string("STOPPED ") + reason + "\n";
            }
        }

        void accept_client()
        {
            const int fd = accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (fd < 0) return;
            if (client_ >= 0)
            {
                const char busy[] = "ERROR busy\n";
                send(fd, busy, sizeof(busy) - 1, MSG_NOSIGNAL);
                close(fd);
                return;
            }
            if (!configure_control_socket(fd))
            {
                close(fd);
                return;
            }
            client_ = fd;
            incoming_.clear();
            outgoing_ = "VH2 READY " + std::to_string(kMaxPwm) + " 300" +
                (cruise_ ? (read_settings_ && write_settings_ ?
                    (drive_ ? " CONTROL_AUTO_SPEED_GS_TEST_YAW_ANGLE\n" : " CONTROL_AUTO_SPEED_GS_TEST_YAW_ANGLE_CHECK\n") :
                    (drive_ ? " CONTROL_AUTO_SPEED\n" : " CONTROL_AUTO_SPEED_CHECK\n")) : "\n");
            if (esc_.read && esc_.write)
                outgoing_.insert(outgoing_.size() - 1, cruise_ ? " ESC_LEAD" : !output_ ? " ESC_ONLY" : " ESC");
            if (profiles_.read && profiles_.write)
                outgoing_.insert(outgoing_.find('\n'), " GEARS");
            if (cruise_ && read_motor_) outgoing_.insert(outgoing_.find('\n'), " BRAKE");
            last_sequence_ = 0;
            if (!cruise_active_ && !stopping_) neutral();
            else if (esc_.read && esc_.write) outgoing_ += esc_status();
        }

        void receive()
        {
            char bytes[512];
            const ssize_t count = recv(client_, bytes, sizeof(bytes), 0);
            if (count == 0) { disconnect(); return; }
            if (count < 0)
            {
                if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) disconnect();
                return;
            }
            incoming_.append(bytes, static_cast<std::size_t>(count));
            if (incoming_.size() > kMaxBuffer) { fail("overflow"); return; }
            // 本轮最多处理 512 字节，发送队列也有上限，看门狗不会被洪泛饿死。
            while (client_ >= 0)
            {
                check_watchdogs();
                const auto end = incoming_.find('\n');
                if (end == std::string::npos) break;
                std::string line = incoming_.substr(0, end);
                incoming_.erase(0, end + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                command(line);
                if (outgoing_.size() > kMaxBuffer) { fail("slow_client"); return; }
            }
        }

        void command(const std::string& line)
        {
            // 制动期间只允许查询、重复停车或立即失能；旧运动指令不能取消制动。
            if (stopping_ && line != "DISARM" && line != "BRAKE" && line.compare(0, 4, "GET_") != 0)
            { outgoing_ += "STOPPING\n"; return; }
            if (line == "BRAKE" && cruise_ && read_motor_)
            {
                if (stopping_) { outgoing_ += "STOPPING\n"; return; }
                pressure_wait_ = false; cruise_reply_.clear();
                reset_esc(); // 先发送负压待机PWM，再允许轮速闭环开始制动。
                const char* reason = cruise_(ControlRequest(CruiseAction::QuickStop));
                if (reason)
                {
                    neutral(); stopped_reason_ = reason;
                    outgoing_ += std::string("STOPPED ") + reason + "\n";
                }
                else
                {
                    armed_ = cruise_active_ = test_active_ = angle_active_ = false;
                    stopping_ = true;
                    outgoing_ += "STOPPING\n";
                }
                return;
            }
            if (profiles_.read && profiles_.write && (line == "GET_GEARS" ||
                line.compare(0, 5, "GEAR_") == 0 || line.compare(0, 14, "SET_TUNING_REV") == 0))
            {
                if (line == "GET_GEARS") { outgoing_ += cruise::profiles_reply(profiles_.read()); return; }
                std::istringstream input(line);
                std::string verb, token, extra;
                std::uint64_t revision = 0, id = 0;
                input >> verb;
                auto snapshot = profiles_.read();
                auto profile = snapshot.current;
                auto action = cruise::ProfileAction::Update;
                bool valid = true;
                if (verb == "GEAR_SAVE" || verb == "GEAR_SELECT")
                {
                    valid = bool(input >> token) && parse_sequence(token, id);
                    action = verb == "GEAR_SAVE" ? cruise::ProfileAction::Save : cruise::ProfileAction::Select;
                }
                else if (verb == "GEAR_ADD") action = cruise::ProfileAction::Add;
                else if (verb != "SET_TUNING_REV") valid = false;
                valid = valid && bool(input >> token) && parse_sequence(token, revision);
                if (valid && action == cruise::ProfileAction::Save) valid = cruise::parse_profile(input, profile);
                else if (valid && action == cruise::ProfileAction::Update) valid = cruise::parse_settings(input, profile.control);
                else if (valid) valid = !(input >> extra);
                const char* error = !valid ? "config" : armed_ || cruise_active_ ? "busy" :
                    profiles_.write(action, static_cast<std::size_t>(id), revision, profile);
                if (error) outgoing_ += std::string("GEAR_ERROR ") + error + "\n";
                outgoing_ += cruise::profiles_reply(profiles_.read());
                return;
            }
            if (line == "GET_ESC" || line.compare(0, 7, "SET_ESC") == 0)
            {
                if (!esc_.read || !esc_.write) { outgoing_ += "ESC_ERROR unsupported\n"; return; }
                if (line == "GET_ESC") { outgoing_ += esc_status(); return; }
                std::istringstream input(line);
                std::string verb, enable, token, extra;
                std::uint64_t duty = 0;
                if (!(input >> verb >> enable >> token) || verb != "SET_ESC" || (input >> extra) ||
                    (enable != "0" && enable != "1") ||
                    !parse_sequence(token, duty) || duty < board::kEscPwmDutyMin || duty > board::kEscPwmDutyMax ||
                    !esc_.write(enable == "1", static_cast<unsigned>(duty)))
                    outgoing_ += "ESC_ERROR range\n";
                else if (pressure_wait_ && enable == "0")
                {
                    neutral();
                    stopped_reason_ = "pressure";
                    outgoing_ += "STOPPED pressure\n";
                }
                else outgoing_ += esc_status();
                return;
            }
            if (!output_ && !cruise_ && line.compare(0, 3, "ARM") == 0)
            {
                fail("motion_disabled"); // 默认入口不允许通过协议绕过两轮电机禁用。
                return;
            }
            if (cruise_ && read_settings_ && write_settings_ && line.compare(0, 10, "ANGLE_TEST") == 0)
            {
                if (armed_ || cruise_active_) { fail("must_disarm"); return; }
                std::istringstream input(line);
                std::string verb, target, kp, kd, ap, rate, extra;
                int angle100 = 0, kp100 = 0;
                std::uint64_t kd1000 = 0, ap100 = 0, rate100 = 0;
                if (!(input >> verb >> target >> kp >> kd >> ap >> rate) || verb != "ANGLE_TEST" || (input >> extra) ||
                    !parse_kp(target, angle100, 36000) || !parse_kp(kp, kp100) || kp100 <= 0 ||
                    (kd != "0" && !parse_sequence(kd, kd1000)) || kd1000 > 50000 ||
                    !parse_sequence(ap, ap100) || ap100 > 2000 ||
                    !parse_sequence(rate, rate100) || rate100 < 100 || rate100 > 72000)
                { fail("angle_parameters"); return; }
                ControlRequest request(CruiseAction::AngleTest);
                request.angle100 = angle100; request.kp100 = kp100; request.kd1000 = static_cast<int>(kd1000);
                request.angle_kp100 = static_cast<int>(ap100); request.rate_limit100 = static_cast<int>(rate100);
                if (const char* reason = cruise_(request))
                { neutral(); stopped_reason_ = reason; outgoing_ += std::string("STOPPED ") + reason + "\n"; return; }
                armed_ = test_active_ = angle_active_ = true; stopped_reason_ = nullptr;
                last_command_ms_ = now_ms();
                outgoing_ += "ANGLE_TEST_ARMED " + std::to_string(angle100) + " " + std::to_string(kp100) + " " +
                    std::to_string(kd1000) + " " + std::to_string(ap100) + " " + std::to_string(rate100) + "\n";
                return;
            }
            if (cruise_ && read_settings_ && write_settings_ && line.compare(0, 8, "YAW_TEST") == 0)
            {
                if (angle_active_ || cruise_active_ || (armed_ && !test_active_)) { fail("must_disarm"); return; }
                std::istringstream input(line);
                std::string verb, target, kp, kd, extra;
                int yaw100 = 0, kp100 = 0;
                std::uint64_t kd1000 = 0;
                if (!(input >> verb >> target >> kp >> kd) || verb != "YAW_TEST" || (input >> extra) ||
                    !parse_kp(target, yaw100, 72000) ||
                    !parse_kp(kp, kp100) || kp100 < 0 ||
                    (kd != "0" && !parse_sequence(kd, kd1000)) || kd1000 > 50000)
                { fail("yaw_parameters"); return; }
                ControlRequest request(CruiseAction::YawTest);
                request.yaw100 = yaw100; request.kp100 = kp100; request.kd1000 = static_cast<int>(kd1000);
                if (const char* reason = cruise_(request))
                { neutral(); stopped_reason_ = reason; outgoing_ += std::string("STOPPED ") + reason + "\n"; return; }
                armed_ = test_active_ = true; stopped_reason_ = nullptr;
                last_command_ms_ = now_ms();
                outgoing_ += "YAW_TEST_ARMED " + std::to_string(yaw100) + " " + std::to_string(kp100) + " " + std::to_string(kd1000) + "\n";
                return;
            }
            if (cruise_ && line.compare(0, 10, "SPEED_TEST") == 0)
            {
                if (cruise_active_ || (armed_ && !test_active_)) { fail("must_disarm"); return; }
                std::istringstream input(line);
                std::string verb, tokens[4], extra;
                std::uint64_t values[4]{};
                int target_mmps = 0, test_turn_mmps = 0;
                bool valid = bool(input >> verb >> tokens[0] >> tokens[1] >> tokens[2] >> tokens[3]) &&
                    parse_kp(tokens[0], target_mmps, 7000);
                for (int i = 1; i < 4; ++i)
                    if ((tokens[i] != "0" && !parse_sequence(tokens[i], values[i])) ||
                        values[i] > (i == 3 ? 10000U : 100000U)) valid = false;
                // 可选第五字段为差速目标(mm/s)，旧四字段仍让两轮同速。
                const bool has_turn = bool(input >> extra);
                if (has_turn && (!parse_kp(extra, test_turn_mmps, 7000) || (input >> extra))) valid = false;
                if (!valid || verb != "SPEED_TEST" || std::abs(target_mmps + test_turn_mmps) > 7000 ||
                    std::abs(target_mmps - test_turn_mmps) > 7000 || (!values[1] && !values[2]))
                { fail("test_parameters"); return; }
                ControlRequest request(CruiseAction::SpeedTest);
                request.speed_mmps = target_mmps; request.turn_mmps = test_turn_mmps;
                request.speed_gains = {double(values[1]), double(values[2]), double(values[3])};
                if (const char* reason = cruise_(request))
                { neutral(); stopped_reason_ = reason; outgoing_ += std::string("STOPPED ") + reason + "\n"; return; }
                armed_ = test_active_ = true; stopped_reason_ = nullptr;
                last_command_ms_ = now_ms();
                outgoing_ += "SPEED_TEST_ARMED " + std::to_string(target_mmps) + " " + std::to_string(values[1]) +
                    " " + std::to_string(values[2]) + " " + std::to_string(values[3]) +
                    (has_turn ? " " + std::to_string(test_turn_mmps) : "") + "\n";
                return;
            }
            if (read_settings_ && write_settings_ && line == "GET_TUNING")
            {
                outgoing_ += "TUNING 2 " + cruise::settings_values(read_settings_()) + "\n";
                return;
            }
            if (read_settings_ && write_settings_ && line.compare(0, 10, "SET_TUNING") == 0)
            {
                if (profiles_.read) { outgoing_ += "TUNING_ERROR revision_required\n"; return; }
                if (armed_ || cruise_active_) { outgoing_ += "TUNING_ERROR busy\n"; return; }
                std::istringstream input(line); std::string verb;
                input >> verb;
                auto setting = read_settings_();
                if (verb != "SET_TUNING" || !cruise::parse_settings(input, setting))
                { outgoing_ += "TUNING_ERROR config\n"; return; }
                if (const char* reason = write_settings_(setting))
                    outgoing_ += std::string("TUNING_ERROR ") + reason + "\n";
                else outgoing_ += "TUNING_SAVED 2 " + cruise::settings_values(read_settings_()) + "\n";
                return;
            }
            if (read_settings_ && write_settings_ && line.compare(0, 9, "ARM_SAVED") == 0)
            {
                if (armed_ || cruise_active_) { outgoing_ += "TUNING_ERROR busy\n"; return; }
                ControlRequest setting(CruiseAction::Arm); setting.use_saved = true;
                std::istringstream input(line); std::string verb, revision, extra;
                input >> verb;
                if (verb != "ARM_SAVED" || (input >> revision &&
                    (!profiles_.read || !parse_sequence(revision, setting.settings_revision) || (input >> extra))))
                { outgoing_ += "TUNING_ERROR config\n"; return; }
                neutral(true); // 只停止底盘，保留用户已开启的负压。
                if (!camera_ready()) { neutral(); outgoing_ += "STOPPED camera_unavailable\n"; return; }
                start_cruise(setting, "SCHEDULE_ARMED 2 " + cruise::settings_values(read_settings_()) + "\n");
                return;
            }
            if (line.compare(0, 9, "GET_MOTOR") == 0 && read_motor_)
            {
                std::istringstream query(line);
                std::string verb, sequence, extra;
                std::uint64_t seq = 0;
                if (!(query >> verb >> sequence) || (verb != "GET_MOTOR" && verb != "GET_MOTOR_YAW" && verb != "GET_MOTOR_ANGLE") || (query >> extra) ||
                    !parse_sequence(sequence, seq)) { fail("motor_query"); return; }
                const auto state = read_motor_();
                if (!std::isfinite(state.left_mps) || !std::isfinite(state.right_mps))
                { fail("motor_feedback"); return; }
                outgoing_ += "MOTOR " + std::to_string(seq) + " " + std::to_string(state.left_pwm) + " " + std::to_string(state.right_pwm) +
                    " " + std::to_string(state.left_limit) + " " + std::to_string(state.right_limit) +
                    " " + std::to_string(static_cast<int>(state.mode)) + " " + std::to_string(state.powered ? 1 : 0) +
                    " " + std::to_string(state.age_ms) +
                    " " + std::to_string(std::lround(state.left_target_mps * 1000)) +
                    " " + std::to_string(std::lround(state.right_target_mps * 1000)) +
                    " " + std::to_string(std::lround(state.left_mps * 1000)) +
                    " " + std::to_string(std::lround(state.right_mps * 1000)) + "\n";
                if ((verb == "GET_MOTOR_YAW" || verb == "GET_MOTOR_ANGLE") && read_settings_ && write_settings_)
                    outgoing_ += "YAW " + std::to_string(seq) + " " + std::to_string(int(state.yaw_valid)) +
                        " " + std::to_string(std::lround(state.target_yaw_dps * 100)) +
                        " " + std::to_string(std::lround(state.measured_yaw_dps * 100)) + "\n";
                if (verb == "GET_MOTOR_ANGLE" && read_settings_ && write_settings_)
                    outgoing_ += "ANGLE " + std::to_string(seq) + " " + std::to_string(int(state.angle_valid)) +
                        " " + std::to_string(std::lround(state.target_angle_deg * 100)) +
                        " " + std::to_string(std::lround(state.angle_deg * 100)) + "\n";
                return;
            }
            if (line == "DISARM")
            {
                neutral();
                stopped_reason_ = "disarmed";
                outgoing_ += "DISARMED\n";
                return;
            }
            if (cruise_active_ && line.compare(0, 3, "ARM") == 0)
            {
                fail("must_disarm"); // 新连接只能观察，不能隐式接管正在运行的巡航。
                return;
            }
            if (line.compare(0, 9, "ARM_SPEED") == 0 || line.compare(0, 10, "ARM_MANUAL") == 0)
            {
                const bool was_armed = armed_;
                const bool manual = line.compare(0, 10, "ARM_MANUAL") == 0;
                if (!cruise_active_) neutral(!manual);
                if (!cruise_) { fail("mode"); return; }
                if (was_armed) { fail("must_disarm"); return; }
                std::istringstream request(line);
                std::string verb, pwm_token, turn_token, kp_token, kd_token, left_token, right_token, extra;
                std::uint64_t speed_mmps = 0, turn_mmps = 0, kd1000 = 0, left_limit = 0, right_limit = 0;
                std::string gain_tokens[3];
                std::uint64_t gains[3]{};
                int kp100 = 0;
                request >> verb;
                const bool parameters = manual ? bool(request >> left_token >> right_token) :
                    bool(request >> pwm_token >> turn_token >> kp_token >> left_token >> right_token >> kd_token
                         >> gain_tokens[0] >> gain_tokens[1] >> gain_tokens[2]);
                bool gains_ok = true;
                if (!manual)
                    for (int i = 0; i < 3; ++i)
                        if ((gain_tokens[i] != "0" && !parse_sequence(gain_tokens[i], gains[i])) ||
                            gains[i] > (i == 2 ? 10000U : 100000U)) gains_ok = false;
                if (!parameters || verb != (manual ? "ARM_MANUAL" : "ARM_SPEED") || (request >> extra) ||
                    !parse_sequence(left_token, left_limit) || left_limit > kMaxPwm ||
                    !parse_sequence(right_token, right_limit) || right_limit > kMaxPwm ||
                    (!manual && (!parse_sequence(pwm_token, speed_mmps) || speed_mmps > 7000 ||
                    !parse_sequence(turn_token, turn_mmps) || turn_mmps > 7000 ||
                    !parse_kp(kp_token, kp100) ||
                    (kd_token != "0" && !parse_sequence(kd_token, kd1000)) || kd1000 > 50000 || !gains_ok || (!gains[0] && !gains[1]))))
                { fail("pwm_parameters"); return; }
                if (!camera_ready()) { fail("camera_unavailable"); return; }
                ControlRequest setting(manual ? CruiseAction::ArmManual : CruiseAction::Arm);
                setting.speed_mmps = static_cast<int>(speed_mmps); setting.turn_mmps = static_cast<int>(turn_mmps);
                setting.speed_gains = {static_cast<double>(gains[0]), static_cast<double>(gains[1]), static_cast<double>(gains[2])};
                setting.kp100 = kp100;
                setting.kd1000 = static_cast<int>(kd1000);
                setting.left_limit = static_cast<int>(left_limit); setting.right_limit = static_cast<int>(right_limit);
                const auto reply = (manual ? "MANUAL_ARMED " : "SPEED_ARMED " + std::to_string(speed_mmps) +
                    " " + std::to_string(turn_mmps) + " " + std::to_string(kp100) + " ") +
                    std::to_string(left_limit) + " " + std::to_string(right_limit) +
                    (manual ? "" : " " + std::to_string(kd1000) + " " + std::to_string(gains[0]) +
                     " " + std::to_string(gains[1]) + " " + std::to_string(gains[2])) + "\n";
                if (!manual) { start_cruise(setting, reply); return; }
                if (const char* reason = cruise_(setting))
                {
                    stopped_reason_ = reason;
                    outgoing_ += std::string("STOPPED ") + reason + "\n";
                    return;
                }
                stopped_reason_ = nullptr;
                armed_ = true;
                cruise_active_ = !manual;
                last_command_ms_ = now_ms();
                outgoing_ += reply;
                return;
            }
            if (line.compare(0, 3, "ARM") == 0)
            {
                neutral();
                if (cruise_) { fail("mode"); return; }
                if (line != "ARM") { fail("syntax"); return; }
                if (!camera_ready()) { fail("camera_unavailable"); return; }
                stopped_reason_ = nullptr;
                armed_ = true;
                last_command_ms_ = now_ms();
                outgoing_ += "ARMED\n";
                return;
            }
            std::istringstream stream(line);
            std::string verb, sequence, extra;
            int left = 0, right = 0;
            std::uint64_t seq = 0;
            const bool parsed = bool(stream >> verb >> sequence) &&
                ((verb == "DRIVE" && bool(stream >> left >> right)) || (cruise_ && (verb == "CRUISE" || verb == "TEST_KEEP")));
            if (!parsed || (stream >> extra) || !parse_sequence(sequence, seq) ||
                left < -kMaxPwm || left > kMaxPwm || right < -kMaxPwm || right > kMaxPwm)
            {
                fail("malformed");
                return;
            }
            if (!armed_)
            {
                // 停车后到达的旧指令仅回告状态，绝不输出或自动重新启用。
                if (stopped_reason_)
                    outgoing_ += std::string("STOPPED ") + stopped_reason_ + "\n";
                else
                    fail("disarmed");
                return;
            }
            if (cruise_ && ((verb == "CRUISE") != cruise_active_ || (verb == "TEST_KEEP") != test_active_)) { fail("mode"); return; }
            if (seq <= last_sequence_) { fail("sequence"); return; }
            if (!cruise_active_ && !test_active_ && !camera_ready())
            {
                neutral();
                stopped_reason_ = "camera";
                outgoing_ += "STOPPED camera\n";
                return;
            }
            last_sequence_ = seq;
            last_command_ms_ = now_ms();
            if (cruise_)
            {
                ControlRequest motion(cruise_active_ || test_active_ ? CruiseAction::Heartbeat : CruiseAction::ManualDrive);
                motion.left = left; motion.right = right;
                if (const char* reason = cruise_(motion))
                {
                    neutral();
                    stopped_reason_ = reason;
                    outgoing_ += std::string("STOPPED ") + reason + "\n";
                    return;
                }
            }
            else output_(left, right);
            outgoing_ += "ACK " + std::to_string(seq) + "\n";
        }

        void flush()
        {
            if (client_ < 0 || outgoing_.empty()) return;
            const ssize_t count = send(client_, outgoing_.data(), outgoing_.size(), MSG_NOSIGNAL);
            if (count > 0) outgoing_.erase(0, static_cast<std::size_t>(count));
            else if (count == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR))
                disconnect();
        }

        int listener_;
        int client_ = -1;
        std::atomic<bool>& running_;
        const std::atomic<std::int64_t>& camera_frame_;
        std::function<void(int, int)> output_;
        CruiseCommand cruise_;
        bool drive_;
        MotorRead read_motor_;
        SettingsRead read_settings_;
        SettingsWrite write_settings_;
        EscPwmControl esc_;
        cruise::ProfileAccess profiles_;
        std::function<bool()> local_start_;
        bool pressure_wait_ = false;
        std::int64_t pressure_ready_ms_ = 0;
        ControlRequest pending_cruise_{CruiseAction::Arm};
        std::string cruise_reply_;
        bool stopping_ = false;
        bool armed_ = false;
        bool cruise_active_ = false;
        bool test_active_ = false; // 独立轮速调试需要心跳，断连即停车，不依赖摄像头。
        bool angle_active_ = false;
        const char* stopped_reason_ = nullptr;
        std::uint64_t last_sequence_ = 0;
        std::int64_t last_command_ms_ = 0;
        std::string incoming_, outgoing_;
    };
//========视觉诊断和参数调试服务器=========
#ifndef TELEOP_TEST_BUILD
std::atomic<std::int64_t> camera_frame_ms{0};
//========遥控服务器运行标志=========
void frame_received() { camera_frame_ms.store(now_ms()); }
//========系统运行标志=========
void terminate_signal(int) { ls_system_running.store(false); }
using car::MotorOutput;
#endif
} // namespace

int open_control_listener() { return make_listener(kPort); }
bool run_cruise_server(int listener, std::atomic<bool>& running,
    const std::atomic<std::int64_t>& camera_frame, CruiseCommand command, bool drive, MotorRead read_motor,
    SettingsRead read_settings, SettingsWrite write_settings, EscPwmControl esc,
    cruise::ProfileAccess profiles, std::function<bool()> local_start)
{
    if (!command || listener < 0) return false;
    ControlServer server(listener, running, camera_frame, [](int, int) {}, std::move(command), drive, std::move(read_motor),
                         std::move(read_settings), std::move(write_settings), std::move(esc), std::move(profiles), std::move(local_start));
    server.run();
    const bool ok = !running.load();
    running.store(false);
    return ok;
}
#ifndef TELEOP_TEST_BUILD
// 复用同一视觉/控制服务；默认入口不构造两轮电机，也不接受其ARM指令。
bool run_with_vision(bool motor_control)
    {
        // 驱动构造函数无法可靠报告初始化失败，先确认寄存器设备可读写。
        const int memory_fd = open("/dev/mem", O_RDWR | O_SYNC | O_CLOEXEC);
        if (memory_fd < 0)
        {
            std::cerr << "[teleop] cannot open /dev/mem for read/write: "
                    << std::strerror(errno)
                    << "; motor initialization skipped. Check board device permissions.\n";
            return false;
        }
        close(memory_fd);
        const int listener = open_control_listener();
        if (listener < 0)
        {
            std::cerr << "[teleop] cannot listen on TCP " << kPort << '\n';
            return false;
        }
        struct sigaction action{}, old_term{};
        action.sa_handler = terminate_signal;
        sigemptyset(&action.sa_mask);
        sigaction(SIGTERM, &action, &old_term);
        camera_frame_ms.store(0);
        std::atomic<bool> worker_ok{true};
        std::atomic<bool> vision_done{false};
        std::promise<bool> initialized;
        std::future<bool> ready = initialized.get_future();
        std::thread worker;
        bool vision_ok = false;
        try
        {
            worker = std::thread([&] {
                std::unique_ptr<MotorOutput> motors;
                std::unique_ptr<car::EscPwm> esc;
                bool ready_sent = false;
                try
                {
                    if (motor_control) motors.reset(new MotorOutput);
                    esc.reset(new car::EscPwm);
                    // 龙邱资源注册表未加锁：先完成电机注册，再允许创建图像服务。
                    initialized.set_value(true);
                    ready_sent = true;
                    std::function<void(int, int)> output;
                    if (motors) output = [&](int left, int right) { motors->set(left, right); };
                    ControlServer server(listener, ls_system_running, camera_frame_ms,
                        std::move(output), {}, false, {}, {}, {},
                        {[&] { return EscPwmState{esc->enabled(), esc->duty()}; },
                         [&](bool enabled, unsigned duty) { return esc->set_output(enabled, duty); }});
                    std::cout << "[teleop] TCP 8090, wheel control=" << (motor_control ? "manual, initial PWM=0" : "disabled")
                              << ", watchdog=300 ms\n";
                    std::cout << "[ESC] IO" << (BOARD_ESC_PWM_PIN & 0xff) << ", " << board::kEscPwmFrequencyHz
                              << "Hz, pressure off, idle=" << board::kEscPwmDutyIdle / 100.0
                              << "%, default on=" << board::kEscPwmDutyStart / 100.0 << "%\n";
                    std::cout << "[teleop] VH2: connect by IP; explicit ARM required, no pairing code\n" << std::flush;
                    server.run();
                }
                catch (const std::exception& error)
                {
                    worker_ok.store(false);
                    std::cerr << "[teleop] " << error.what() << '\n';
                    if (!ready_sent) initialized.set_value(false);
                }
                ls_system_running.store(false);
                if (motors) motors->set(0, 0);
                // PWM 已停止；待图像服务析构完成后，再注销电机资源，避免注册表竞争。
                while (!vision_done.load())
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                esc.reset();
                motors.reset();
            });
            if (ready.get()) vision_ok = vision::stream_gray_http(frame_received);
        }
        catch (const std::exception& error)
        {
            std::cerr << "[teleop] " << error.what() << '\n';
        }
        ls_system_running.store(false);
        vision_done.store(true);
        if (worker.joinable()) worker.join();
        close(listener);
        sigaction(SIGTERM, &old_term, nullptr);
        return vision_ok && worker_ok.load();
    }
#endif
} // namespace teleop
