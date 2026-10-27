#include "vofa.hpp"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <system_error>
#include <utility>

namespace vofa
{
namespace
{
using Clock = std::chrono::steady_clock;
bool send_frame(int fd, const Frame& frame)
{
    std::size_t offset = 0;
    // 观察连接可以容忍短时接收卡顿；只等待本帧，不占用控制锁或积累历史拍。
    const auto deadline = Clock::now() + std::chrono::milliseconds(500);
    while (offset < frame.size())
    {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline-Clock::now()).count();
        if (remaining <= 0) { errno = ETIMEDOUT; return false; }
        const auto n = send(fd, frame.data()+offset, frame.size()-offset, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
        {
            pollfd event{fd, POLLOUT, 0};
            const auto ready = poll(&event, 1, static_cast<int>(remaining));
            if (ready < 0 && errno == EINTR) continue;
            if (ready == 0) { errno = ETIMEDOUT; return false; }
            if (ready < 0) return false;
            if (!(event.revents & POLLOUT)) { errno = ECONNRESET; return false; }
            continue;
        }
        if (n == 0) { errno = EPIPE; return false; }
        if (n < 0) return false;
        offset += static_cast<std::size_t>(n);
    }
    return true;
}
}

bool encode(const cruise::MotorState& state, Frame& frame)
{
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "JustFloat needs IEEE754 float32");
    if (state.control_age_ms > 20) return false; // 不把停止更新的轮速反复标成新采样。
    const float values[] = {
        static_cast<float>(state.left_target_mps), static_cast<float>(state.left_mps),
        static_cast<float>(state.right_target_mps), static_cast<float>(state.right_mps),
        static_cast<float>(state.left_calculated_pwm), static_cast<float>(state.left_pwm),
        static_cast<float>(state.right_calculated_pwm), static_cast<float>(state.right_pwm)};
    for (unsigned i = 0; i < 8; ++i)
    {
        if (!std::isfinite(values[i])) return false;
        std::uint32_t bits;
        std::memcpy(&bits, &values[i], sizeof(bits));
        for (unsigned byte = 0; byte < 4; ++byte)
            frame[i*4+byte] = static_cast<std::uint8_t>(bits >> (byte*8));
    }
    frame[32] = 0; frame[33] = 0; frame[34] = 0x80; frame[35] = 0x7f;
    return true;
}

Server::Server(std::function<cruise::MotorState()> read) : read_(std::move(read)) {}
Server::~Server()
{
    stop_.store(true);
    if (worker_.joinable()) worker_.join();
    if (listener_ >= 0) close(listener_);
}
bool Server::start(std::uint16_t port)
{
    if (listener_ >= 0 || !read_) return false;
    listener_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (listener_ < 0) return false;
    int one = 1;
    setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_ANY); address.sin_port = htons(port);
    socklen_t size = sizeof(address);
    if (bind(listener_, reinterpret_cast<sockaddr*>(&address), size) || listen(listener_, 1) ||
        getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &size))
    { close(listener_); listener_ = -1; return false; }
    port_ = ntohs(address.sin_port);
    try { worker_ = std::thread(&Server::serve, this); }
    catch (const std::system_error&) { close(listener_); listener_ = -1; return false; }
    return true;
}

void Server::serve()
{
    int client = -1;
    auto next = Clock::now();
    try
    {
        while (!stop_.load())
        {
            const auto remaining = next-Clock::now();
            // 向上取整，避免最后不足1ms时poll(0)空转占用CPU。
            const int wait = remaining > Clock::duration::zero() ?
                static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(remaining).count()+1) : 0;
            pollfd events[] = {{listener_, POLLIN, 0}, {client, POLLIN, 0}};
            const int ready = poll(events, 2, client < 0 ? 100 : wait);
            if (ready < 0) { if (errno == EINTR) continue; break; }
            if (events[0].revents & (POLLERR | POLLHUP | POLLNVAL)) break;
            if (events[0].revents & POLLIN)
            {
                const int incoming = accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
                if (incoming >= 0)
                {
                    if (client >= 0)
                    {
                        close(incoming);
                        std::cerr << "[VOFA] 拒绝额外观察连接，保留原客户端。\n";
                    }
                    else
                    {
                        client = incoming;
                        int one = 1, buffer = 4096;
                        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                        setsockopt(client, SOL_SOCKET, SO_SNDBUF, &buffer, sizeof(buffer));
                        next = Clock::now();
                        continue; // poll结果仍属于旧连接，下一轮才读新连接。
                    }
                }
            }
            bool disconnected = events[1].revents & (POLLERR | POLLHUP | POLLNVAL);
            const char* reason = disconnected ? "socket_closed" : "peer_closed";
            if (client >= 0 && (events[1].revents & POLLIN))
            {
                char ignored[256];
                const auto n = recv(client, ignored, sizeof(ignored), MSG_DONTWAIT);
                disconnected = disconnected || n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
            }
            if (client >= 0 && !disconnected && Clock::now() >= next)
            {
                Frame frame;
                if (encode(read_(), frame) && !send_frame(client, frame))
                {
                    disconnected = true;
                    reason = errno == ETIMEDOUT ? "send_timeout_500ms" : "send_failed";
                }
                // ponytail: 仅最新快照，不建历史发送队列；网络慢时不补发旧控制拍。
                next = Clock::now() + std::chrono::milliseconds(kPeriodMs);
            }
            if (disconnected && client >= 0)
            {
                std::cerr << "[VOFA] 观察连接关闭：" << reason << '\n';
                close(client); client = -1;
            }
        }
    }
    catch (const std::exception& error) { std::cerr << "[VOFA] 观察连接退出：" << error.what() << '\n'; }
    if (client >= 0) close(client);
}
}
