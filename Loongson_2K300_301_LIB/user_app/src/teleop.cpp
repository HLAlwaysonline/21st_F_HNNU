#include "teleop.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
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
#include "lq_signal_handle.hpp"
#include "vision.hpp"
#endif

namespace teleop
{
namespace
{
constexpr int kPort = 8090;
constexpr int kMaxPwm = 4000;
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

// 不接触硬件的协议和看门狗；测试用回调记录输出。
class ControlServer
    {
    public:
        ControlServer(int listener, std::atomic<bool>& running,
                    const std::atomic<std::int64_t>& camera_frame,
                    std::function<void(int, int)> output, CruiseCommand cruise = {}, bool drive = false)
            : listener_(listener), running_(running), camera_frame_(camera_frame),
            output_(std::move(output)), cruise_(std::move(cruise)), drive_(drive) {}

        ~ControlServer() { disconnect(); }

        void run()
        {
            output_(0, 0);
            while (running_.load())
            {
                check_watchdogs();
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
            disconnect();
        }

    private:
        bool camera_ready() const
        {
            const auto frame = camera_frame_.load();
            return frame > 0 && now_ms() - frame < kCameraTimeoutMs;
        }

        void neutral()
        {
            if (cruise_) cruise_(CruiseAction::Stop, 0, 0, 0);
            output_(0, 0);
            armed_ = false;
        }

        void disconnect()
        {
            neutral();
            if (client_ >= 0) close(client_);
            client_ = -1;
            incoming_.clear();
            outgoing_.clear();
            last_sequence_ = 0;
            stopped_reason_ = nullptr;
        }

        void fail(const char* reason)
        {
            neutral();
            const std::string message = std::string("ERROR ") + reason + "\n";
            // 非阻塞尽力发送错误；无论发送结果如何都立即断开并停车。
            if (client_ >= 0) send(client_, message.data(), message.size(), MSG_NOSIGNAL);
            disconnect();
        }

        void check_watchdogs()
        {
            if (!armed_) return;
            const char* reason = nullptr;
            if (!camera_ready()) reason = "camera";
            else if (now_ms() - last_command_ms_ >= kCommandTimeoutMs) reason = "timeout";
            else if (cruise_) reason = cruise_(CruiseAction::Check, 0, 0, 0);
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
            outgoing_ = "VH2 READY " + std::to_string(cruise_ ? 1600 : kMaxPwm) + " 300" +
                (cruise_ ? (drive_ ? " CRUISE_TUNE\n" : " CRUISE_TUNE_CHECK\n") : "\n");
            last_sequence_ = 0;
            neutral();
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
            if (line == "DISARM")
            {
                neutral();
                stopped_reason_ = "disarmed";
                outgoing_ += "DISARMED\n";
                return;
            }
            if (line.compare(0, 10, "ARM_CRUISE") == 0)
            {
                const bool was_armed = armed_;
                neutral();
                if (!cruise_) { fail("mode"); return; }
                if (was_armed) { fail("must_disarm"); return; }
                std::istringstream request(line);
                std::string verb, pwm_token, turn_token, kp_token, extra;
                std::uint64_t pwm = 0, turn = 0, kp100 = 0;
                if (!(request >> verb >> pwm_token >> turn_token >> kp_token) || verb != "ARM_CRUISE" ||
                    (request >> extra) || !parse_sequence(pwm_token, pwm) || pwm > 1600 ||
                    !parse_sequence(turn_token, turn) || turn > 3200 ||
                    !parse_sequence(kp_token, kp100) || kp100 < 10 || kp100 > 5000)
                { fail("pwm_parameters"); return; }
                if (!camera_ready()) { fail("camera_unavailable"); return; }
                if (const char* reason = cruise_(CruiseAction::Arm, static_cast<int>(pwm),
                                                static_cast<int>(turn), static_cast<int>(kp100)))
                {
                    stopped_reason_ = reason;
                    outgoing_ += std::string("STOPPED ") + reason + "\n";
                    return;
                }
                stopped_reason_ = nullptr;
                armed_ = true;
                last_command_ms_ = now_ms();
                outgoing_ += "CRUISE_ARMED " + std::to_string(pwm) + " " + std::to_string(turn) +
                             " " + std::to_string(kp100) + "\n";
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
            const bool parsed = cruise_ ? bool(stream >> verb >> sequence) && verb == "CRUISE" :
                bool(stream >> verb >> sequence >> left >> right) && verb == "DRIVE";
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
            if (seq <= last_sequence_) { fail("sequence"); return; }
            if (!camera_ready())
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
                if (const char* reason = cruise_(CruiseAction::Heartbeat, 0, 0, 0))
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
        bool armed_ = false;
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
    const std::atomic<std::int64_t>& camera_frame, CruiseCommand command, bool drive)
{
    if (!command || listener < 0) return false;
    ControlServer server(listener, running, camera_frame, [](int, int) {}, std::move(command), drive);
    server.run();
    const bool ok = !running.load();
    running.store(false);
    return ok;
}
#ifndef TELEOP_TEST_BUILD
// 同时运行摄像头预览和 TCP 遥控；仅显式 --teleop 启动。
bool run_with_vision()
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
                bool ready_sent = false;
                try
                {
                    motors.reset(new MotorOutput);
                    // 龙邱资源注册表未加锁：先完成电机注册，再允许创建图像服务。
                    initialized.set_value(true);
                    ready_sent = true;
                    ControlServer server(listener, ls_system_running, camera_frame_ms,
                        [&](int left, int right) { motors->set(left, right); });
                    std::cout << "[teleop] TCP 8090, initial PWM=0, max=" << kMaxPwm
                              << ", watchdog=300 ms\n";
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
