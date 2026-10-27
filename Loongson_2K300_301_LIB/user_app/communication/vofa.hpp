#ifndef USER_APP_VOFA_HPP
#define USER_APP_VOFA_HPP

#include "cruise_control.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>

namespace vofa
{
constexpr std::uint16_t kPort = 8092;
constexpr int kPeriodMs = 5; // 请求200Hz，实际受控制采样、线程调度和网络影响。
using Frame = std::array<std::uint8_t, 36>; // 8个小端float + 00 00 80 7F。
// L目标/实测速度、R目标/实测速度、L计算/提交PWM、R计算/提交PWM。
bool encode(const cruise::MotorState& state, Frame& frame);

// 仅上传快照。接收字节直接丢弃，没有PID写入、启用或电机控制入口。
class Server
{
public:
    explicit Server(std::function<cruise::MotorState()> read);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    bool start(std::uint16_t port = kPort);
    std::uint16_t port() const { return port_; }
private:
    void serve();
    std::function<cruise::MotorState()> read_;
    std::atomic<bool> stop_{false};
    std::thread worker_;
    int listener_ = -1;
    std::uint16_t port_ = 0;
};
}
#endif
