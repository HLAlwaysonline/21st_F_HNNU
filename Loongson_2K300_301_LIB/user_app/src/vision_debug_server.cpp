#include "vision_debug_server.hpp"

#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>

namespace vision
{
namespace
{
constexpr int kPort = 8091;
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
DebugServer::DebugServer(std::atomic<bool>& app_running)
    : app_running_(app_running), config_(camera_debug_config()), applied_config_(config_) {}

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
//========发布最新诊断结果=========
void DebugServer::publish(const ElementDiagnostic& result,
                          const VisionResult& path, const DebugConfig& applied)
    {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = result;
    latest_path_ = path;
    applied_config_ = applied;
    }
//========发送当前状态给客户端=========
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
        out << "STATE 2 " << d.frame << ' ' << d.threshold_used << ' '
            << d.start_y << ' ' << d.start_left << ' ' << d.start_right << ' '
            << d.target_y << ' ' << d.target_left << ' ' << d.target_right << ' '
            << d.valid_rows << ' ' << d.left_expand << ' ' << d.right_expand << ' '
            << d.candidate << ' ' << c.threshold << ' ' << int(c.auto_threshold) << ' '
            << c.bottom_skip << ' ' << c.min_width << ' ' << c.max_shift << ' '
            << c.lookahead << ' ' << c.cross_expand << ' ' << c.ring_expand << ' '
            << c.stable_limit << '\n';
    std::ostringstream path_out;
    path_out << "PATH 2 " << path.frame << ' ' << path.timestamp_ms << ' '
             << int(path.valid) << ' ' << path.target_y << ' '
             << path.center_x2 << ' ' << path.deviation_x2 << ' '
             << path.road_width << ' ' << path.valid_rows << '\n';
        const auto& usage = system_monitor_.latest();
        std::ostringstream system_out;
        system_out << "SYSTEM 1 " << usage.timestamp_ms << ' ' << usage.cpu_x100 << ' '
                   << usage.memory_used_kib << ' ' << usage.memory_total_kib << '\n';
        return send_line(client, out.str() + path_out.str() + system_out.str());
    }
//========处理客户端命令=========
bool DebugServer::command(int client, const std::string& line)
    {
        if (line == "GET") return send_state(client);
        std::istringstream input(line);
        std::string verb, extra;
        DebugConfig c;
        int automatic = -1;
        if (!(input >> verb) || verb != "SET" ||
            !(input >> c.threshold >> automatic >> c.bottom_skip >> c.min_width
                    >> c.max_shift >> c.lookahead >> c.cross_expand
                    >> c.ring_expand >> c.stable_limit) ||
            (input >> extra) || (automatic != 0 && automatic != 1))
        {
            return send_line(client, "ERR syntax\n");
        }
        c.auto_threshold = automatic == 1;
        if (!valid_debug_config(c,kCameraHeight))
        {
            return send_line(client, "ERR range\n");
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            config_ = c;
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
                    if (client >= 0) close(client);
                    client = next;
                    incoming.clear();
                    if (!send_line(client, "BOARDVISION 2\n"))
                    {
                        close(client);
                        client = -1;
                    }
                    // poll 中的第二个描述符仍是旧连接，下一轮再读新连接。
                    continue;
                }
            }
            if (client < 0) continue;
            if (sockets[1].revents & (POLLERR | POLLHUP | POLLNVAL))
            {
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
                    close(client);
                    client = -1;
                    incoming.clear();
                    continue;
                }
                incoming.append(buffer, static_cast<std::size_t>(got));
                if (incoming.size() > 512)
                {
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
                        close(client);
                        client = -1;
                        incoming.clear();
                        break;
                    }
                }
            }
        }
        if (client >= 0) close(client);
    }
} 
