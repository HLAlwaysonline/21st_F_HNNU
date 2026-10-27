// 原生TCP → 真实巡航控制/门控 → 模拟PWM；不链接任何硬件驱动。
#define TELEOP_TEST_BUILD
#include "../../communication/teleop.cpp"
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
        sockaddr_in address{};
        address.sin_family = AF_INET; address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const auto deadline = clock_ns() + 200000000;
        while (true)
        {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            assert(fd >= 0 && connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
            timeval timeout{2, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            const auto banner = line();
            if (banner == "VH2 READY 2500 300 CONTROL_PD") break;
            // 上一测试连接EOF与新accept可能同一轮就绪；单控制端应先拒绝，测试稍后重连。
            assert(banner == "ERROR busy" && clock_ns() < deadline);
            close(fd);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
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
    void start(int pwm = 1400, int turn = 2000, int kp100 = 5000, int left_limit = 2500, int right_limit = 2500, int kd1000 = 0)
    {
        send_text("ARM_CRUISE " + std::to_string(pwm) + " " + std::to_string(turn) + " " +
                  std::to_string(kp100) + " " + std::to_string(left_limit) + " " +
                  std::to_string(right_limit) + " " + std::to_string(kd1000) + "\nCRUISE 1\n");
        const auto armed = line();
        const auto ack = line();
        const auto expected = "CRUISE_ARMED " + std::to_string(pwm) + " " + std::to_string(turn) +
                              " " + std::to_string(kp100) + " " + std::to_string(left_limit) + " " + std::to_string(right_limit) + " " + std::to_string(kd1000);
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
    std::atomic<bool> update_camera{true};
    cruise::Config config; config.gyro_z_sign = -1;
    cruise::RemoteSession session(config, !serve, [&](int l, int r) {
        if (serve && (left.load() != l || right.load() != r))
            std::cout << "OUTPUT " << l << ' ' << r << std::endl;
        left.store(l); right.store(r);
    });
    const auto command = [&](const teleop::ControlRequest& request) -> const char* {
        switch (request.action)
        {
        case teleop::CruiseAction::Arm:
        {
            const char* reason = session.arm(clock_ns(), request.pwm, request.turn, request.kp100 / 100.0,
                                            request.left_limit, request.right_limit, request.kd1000 / 1000.0);
            if (serve && !reason) std::cout << "APPLIED " << request.pwm << ' ' << request.turn << ' ' << request.kp100
                << ' ' << request.left_limit << ' ' << request.right_limit << ' ' << request.kd1000 << std::endl;
            return reason;
        }
        case teleop::CruiseAction::Heartbeat: return session.heartbeat();
        case teleop::CruiseAction::Stop: session.stop(); return nullptr;
        case teleop::CruiseAction::Check: return session.fault(clock_ns());
        case teleop::CruiseAction::ArmManual: return session.arm_manual(request.left_limit, request.right_limit);
        case teleop::CruiseAction::ManualDrive: return session.manual_drive(request.left, request.right, clock_ns());
        }
        return "command";
    };
    teleop::ControlServer server(listener, running, camera, [](int, int) {}, command, !serve,
        [&] { return session.motor_state(clock_ns()); });
    std::thread control([&] {
        while (running.load())
        {
            const auto now = clock_ns();
            const int mode = fault_case.load();
            cruise::Input input;
            input.vision_valid = mode != 1; input.vision_ns = now;
            input.imu_valid = mode != 2; input.imu_ns = now;
            if (mode != 3) session.step(input, now, mode != 4);
            camera.store(update_camera.load() ? teleop::now_ms() : 0);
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
        {
            Client client(port);
            client.send_text("GET_MOTOR 1\n");
            assert(client.line() == "MOTOR 1 0 0 2500 2500 0 1 0");
        }
        {
            Client client(port);
            client.send_text("ARM_MANUAL 1800 900\nDRIVE 1 2500 -2500\n");
            assert(client.line() == "MANUAL_ARMED 1800 900" && client.line() == "ACK 1");
            wait(true);
            assert(left.load() == 1800 && right.load() == -900);
            fault_case.store(1); // 无法识别赛道时仍可手动移回，不被自动线程清零。
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            client.send_text("GET_MOTOR 2\n");
            const auto manual_state = client.line();
            assert(manual_state.find("MOTOR 2 1800 -900 1800 900 1 1 ") == 0);
            client.send_text("DISARM\n");
            assert(client.line() == "DISARMED"); wait(false);
            fault_case.store(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            client.send_text("ARM_CRUISE 1400 200 5000 1800 900 0\nCRUISE 2\n");
            assert(client.line() == "CRUISE_ARMED 1400 200 5000 1800 900 0" && client.line() == "ACK 2");
            wait(true);
            assert(left.load() == 1400 && right.load() == 900);
            client.send_text("DRIVE 3 1000 1000\n");
            assert(client.line() == "ERROR mode"); wait(false);
        }
        {
            Client client(port);
            client.send_text("ARM_MANUAL 2500 2500\nDRIVE 1 1500 1500\n");
            assert(client.line() == "MANUAL_ARMED 2500 2500" && client.line() == "ACK 1");
            wait(true);
            for (int seq = 1; seq <= 3; ++seq)
            {
                client.send_text("GET_MOTOR " + std::to_string(seq) + "\n");
                assert(client.line().find("MOTOR " + std::to_string(seq) + " ") == 0);
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
            } // 只读PWM查询不算控制心跳，不能延续行驶许可。
            assert(client.line() == "STOPPED timeout"); wait(false);
            client.send_text("DRIVE 2 1500 1500\n");
            assert(client.line().compare(0, 8, "STOPPED ") == 0); wait(false);
        }
        {
            Client client(port);
            client.send_text("ARM_MANUAL 2500 2500\nDRIVE 1 1500 1500\n");
            assert(client.line() == "MANUAL_ARMED 2500 2500" && client.line() == "ACK 1"); wait(true);
        }
        wait(false); // 手动EOF同样归零。
        {
            Client client(port);
            client.send_text("ARM_MANUAL 2500 2500\nDRIVE 1 1500 1500\n");
            assert(client.line() == "MANUAL_ARMED 2500 2500" && client.line() == "ACK 1"); wait(true);
            update_camera.store(false);
            camera.store(0);
            assert(client.line() == "STOPPED camera"); wait(false);
            update_camera.store(true);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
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
            client.send_text("ARM_CRUISE 1400 200 5000 2500 2500 0\nCRUISE 3\n");
            assert(client.line() == "CRUISE_ARMED 1400 200 5000 2500 2500 0" && client.line() == "ACK 3");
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
            Client client(port); client.start(1500, 400, 650, 2500, 2500, 50); wait(true);
            assert(left.load() == 1500 && right.load() == 1500);
            client.send_text("ARM_CRUISE 1300 300 650 2500 2500 0\n");
            assert(client.line() == "ERROR must_disarm"); wait(false);
        }
        { Client client(port); client.start(2500, 5000); wait(true);
          assert(left.load() == 2500 && right.load() == 2500); }
        wait(false);
        for (int kp100 : {-15000, 0, 15000, -1, 1})
        {
            Client client(port); client.start(1400, 2000, kp100); wait(true);
            assert(left.load() == 1400 && right.load() == 1400);
            client.send_text("DISARM\n");
            assert(client.line() == "DISARMED"); wait(false);
        }
        for (const auto& bad : {"ARM_CRUISE", "ARM_CRUISE 1500 200", "ARM_CRUISE 0 200 240 2500 2500 0", "ARM_CRUISE 2501 200 240 2500 2500 0",
                "ARM_CRUISE 1400 -1 240 2500 2500 0", "ARM_CRUISE 1400 0 240 2500 2500 0", "ARM_CRUISE 1400 5001 240 2500 2500 0",
                "ARM_CRUISE 1500 1.5 240 2500 2500 0", "ARM_CRUISE +1500 200 240 2500 2500 0", "ARM_CRUISE 1500 200 240 2500 2500 junk",
                "ARM_CRUISE 9999999999999999999999 200 240 2500 2500 0", "ARM_CRUISE 1500 200 -15001 2500 2500 0",
                "ARM_CRUISE 1500 200 15001 2500 2500 0", "ARM_CRUISE 1500 200 NaN 2500 2500 0", "ARM_CRUISE 1500 200 2.4 2500 2500 0",
                "ARM_CRUISE 1500 200 5000 0 2500 0", "ARM_CRUISE 1500 200 5000 2500 2501 0",
                "ARM_MANUAL 0 2500", "ARM_MANUAL 2500 -1", "ARM_MANUAL 2501 2500",
                "ARM_CRUISE 1400 150 5000 2500 2500", // 旧五参数不能悄悄忽略KD。
                "ARM_CRUISE 1400 150 5000 2500 2500 -1", "ARM_CRUISE 1400 150 5000 2500 2500 50001",
                "ARM_CRUISE 1400 150 5000 2500 2500 NaN", "ARM_CRUISE 1400 150 5000 2500 2500 0.05",
                "ARM_CRUISE 1400 2000 - 2500 2500 0", "ARM_CRUISE 1400 2000 --1 2500 2500 0",
                "ARM_CRUISE 1400 2000 +1 2500 2500 0", "ARM_CRUISE 1400 2000 -999999999999999999999 2500 2500 0"})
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
