// 原生TCP → 真实巡航控制/门控 → 模拟PWM；不链接任何硬件驱动。
#define TELEOP_TEST_BUILD
#include "../src/teleop.cpp"
#include "cruise_control.hpp"
#include <cassert>
#include <csignal>

namespace
{
std::atomic<bool> running{true};
void stop_signal(int) { running.store(false); }
std::uint64_t clock_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
class Client
{
public:
    explicit Client(int port)
    {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address{};
        address.sin_family = AF_INET; address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(fd >= 0 && connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
        timeval timeout{2, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        assert(line() == "VH2 READY 2500 300 CRUISE_TUNE");
    }
    ~Client() { close(fd); }
    void send_text(const std::string& text)
    {
        assert(send(fd, text.data(), text.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(text.size()));
    }
    std::string line()
    {
        std::string text; char c;
        while (recv(fd, &c, 1, 0) == 1) { if (c == '\n') return text; text += c; }
        return text;
    }
    void start(int pwm = 1400, int turn = 200, int kp100 = 240)
    {
        send_text("ARM_CRUISE " + std::to_string(pwm) + " " + std::to_string(turn) + " " +
                  std::to_string(kp100) + "\nCRUISE 1\n");
        const auto armed = line();
        const auto ack = line();
        const auto expected = "CRUISE_ARMED " + std::to_string(pwm) + " " + std::to_string(turn) +
                              " " + std::to_string(kp100);
        if (armed != expected || ack != "ACK 1")
            std::cerr << "start replies: " << armed << " / " << ack << '\n';
        assert(armed == expected && ack == "ACK 1");
    }
private:
    int fd;
};
}
int main(int argc, char** argv)
{
    const bool serve = argc == 3 && std::string(argv[1]) == "--serve";
    const int listener = teleop::make_listener(serve ? std::stoi(argv[2]) : 0, INADDR_LOOPBACK);
    assert(listener >= 0);
    sockaddr_in address{}; socklen_t length = sizeof(address);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&address), &length) == 0);
    const int port = ntohs(address.sin_port);
    std::atomic<int> left{0}, right{0}, fault_case{0};
    std::atomic<std::int64_t> camera{teleop::now_ms()};
    cruise::Config config; config.gyro_z_sign = -1;
    cruise::RemoteSession session(config, !serve, [&](int l, int r) {
        if (serve && (left.load() != l || right.load() != r))
            std::cout << "OUTPUT " << l << ' ' << r << std::endl;
        left.store(l); right.store(r);
    });
    const auto command = [&](teleop::CruiseAction action, int pwm, int turn, int kp100) -> const char* {
        switch (action)
        {
        case teleop::CruiseAction::Arm:
        {
            const char* reason = session.arm(clock_ns(), pwm, turn, kp100 / 100.0);
            if (serve && !reason) std::cout << "APPLIED " << pwm << ' ' << turn << ' ' << kp100 << std::endl;
            return reason;
        }
        case teleop::CruiseAction::Heartbeat: return session.heartbeat();
        case teleop::CruiseAction::Stop: session.stop(); return nullptr;
        case teleop::CruiseAction::Check: return session.fault(clock_ns());
        }
        return "command";
    };
    teleop::ControlServer server(listener, running, camera, [](int, int) {}, command, !serve);
    std::thread control([&] {
        while (running.load())
        {
            const auto now = clock_ns();
            const int mode = fault_case.load();
            cruise::Input input;
            input.vision_valid = mode != 1; input.vision_ns = now;
            input.imu_valid = mode != 2; input.imu_ns = now;
            if (mode != 3) session.step(input, now, mode != 4);
            camera.store(teleop::now_ms());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        session.stop();
    });
    std::thread network([&] { server.run(); });
    const auto wait = [&](bool moving) {
        const auto end = clock_ns() + 200000000;
        while ((left.load() > 0 || right.load() > 0) != moving && clock_ns() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert((left.load() > 0 || right.load() > 0) == moving);
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    if (serve)
    {
        signal(SIGINT, stop_signal); signal(SIGTERM, stop_signal);
        std::cout << "LISTEN " << port << std::endl;
        while (running.load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    else
    {
        wait(false);
        for (int mode = 1; mode <= 4; ++mode)
        {
            Client client(port);
            client.start(); wait(true);
            assert(left.load() == 1400 && right.load() == 1400);
            fault_case.store(mode);
            assert(client.line().compare(0, 8, "STOPPED ") == 0);
            wait(false);
            fault_case.store(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            client.send_text("CRUISE 2\n");
            assert(client.line().compare(0, 8, "STOPPED ") == 0);
            wait(false); // 输入恢复和迟到心跳不重启。
            client.send_text("ARM_CRUISE 1400 200 240\nCRUISE 3\n");
            assert(client.line() == "CRUISE_ARMED 1400 200 240" && client.line() == "ACK 3");
            wait(true);
            client.send_text("DISARM\n");
            assert(client.line() == "DISARMED"); wait(false);
        }
        {
            Client client(port); client.start(); wait(true);
            assert(client.line() == "STOPPED timeout"); wait(false);
        }
        { Client client(port); client.start(); wait(true); }
        wait(false); // EOF停车。
        { Client client(port); client.send_text("ARM\n"); assert(client.line() == "ERROR mode"); }
        wait(false);
        {
            Client client(port); client.start(1500, 400, 650); wait(true);
            assert(left.load() == 1500 && right.load() == 1500);
            client.send_text("ARM_CRUISE 1300 300 650\n");
            assert(client.line() == "ERROR must_disarm"); wait(false);
        }
        { Client client(port); client.start(2500, 5000); wait(true);
          assert(left.load() == 2500 && right.load() == 2500); }
        wait(false);
        for (const auto& bad : {"ARM_CRUISE", "ARM_CRUISE 1500 200", "ARM_CRUISE 0 200 240", "ARM_CRUISE 2501 200 240",
                "ARM_CRUISE 1400 -1 240", "ARM_CRUISE 1400 0 240", "ARM_CRUISE 1400 5001 240",
                "ARM_CRUISE 1500 1.5 240", "ARM_CRUISE +1500 200 240", "ARM_CRUISE 1500 200 240 junk",
                "ARM_CRUISE 9999999999999999999999 200 240", "ARM_CRUISE 1500 200 9",
                "ARM_CRUISE 1500 200 5001", "ARM_CRUISE 1500 200 NaN", "ARM_CRUISE 1500 200 2.4"})
        {
            Client client(port); client.send_text(std::string(bad) + "\n");
            assert(client.line() == "ERROR pwm_parameters"); wait(false);
        }
        running.store(false);
    }
    network.join(); control.join(); close(listener);
    assert(left.load() == 0 && right.load() == 0);
    std::cout << "PASS: TCP cruise gate, stop/EOF/timeout, sensor faults, stall and explicit rearm\n";
}
