// 真实TCP协议和控制器，使用内存中的编码器/PWM，不访问板端硬件。
#define TELEOP_TEST_BUILD
#include "../../communication/teleop.cpp"
#include <cassert>
#include <csignal>

namespace
{
std::atomic<bool> running{true};
void stop(int) { running.store(false); }
std::uint64_t ns()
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
        assert(fd >= 0);
        sockaddr_in address{}; address.sin_family = AF_INET;
        address.sin_port = htons(port); address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
        timeval timeout{2, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        assert(line() == "VH2 READY 7000 300 CONTROL_AUTO_SPEED BRAKE");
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
    int fd = -1;
};
}
int main(int argc, char** argv)
{
    const bool serve = argc == 3 && std::string(argv[1]) == "--serve";
    const int listener = teleop::make_listener(0, INADDR_LOOPBACK);
    assert(listener >= 0);
    sockaddr_in address{}; socklen_t size = sizeof(address);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) == 0);
    const int port = ntohs(address.sin_port);
    std::atomic<std::int64_t> camera{teleop::now_ms()};
    std::atomic<int> left{0}, right{0};
    cruise::Config config; config.gyro_z_sign = 1;
    cruise::RemoteSession session(config, !serve, [&](int l, int r) { left.store(l); right.store(r); });
    const auto command = [&](const teleop::ControlRequest& request) -> const char* {
        switch (request.action)
        {
        case teleop::CruiseAction::YawTest: return "mode"; // 此旧协议夹具不提供角速度测试。
        case teleop::CruiseAction::AngleTest: return "mode";
        case teleop::CruiseAction::Arm:
        {
            const char* reason = session.arm(ns(), request.speed_mmps / 1000.0,
                request.turn_mmps / 1000.0, request.kp100 / 100.0, request.left_limit,
                request.right_limit, request.kd1000 / 1000.0, request.speed_gains);
            if (serve && !reason)
                std::cout << "SPEED_APPLIED " << request.speed_mmps << ' ' << request.turn_mmps
                          << ' ' << request.kp100 << ' ' << request.left_limit << ' ' << request.right_limit
                          << ' ' << request.kd1000 << ' ' << request.speed_gains.kp << ' '
                          << request.speed_gains.ki << ' ' << request.speed_gains.kd << std::endl;
            return reason;
        }
        case teleop::CruiseAction::QuickStop: return session.quick_stop(ns());
        case teleop::CruiseAction::Stop: session.stop(); return nullptr;
        case teleop::CruiseAction::Heartbeat: return session.heartbeat();
        case teleop::CruiseAction::Check: return session.fault(ns());
        case teleop::CruiseAction::ArmManual: return session.arm_manual(request.left_limit, request.right_limit);
        case teleop::CruiseAction::ManualDrive: return session.manual_drive(request.left, request.right, ns());
        case teleop::CruiseAction::SpeedTest: return session.speed_test(ns(), request.speed_mmps / 1000.0, request.speed_gains);
        }
        return "command";
    };
    teleop::ControlServer server(listener, running, camera, [](int, int) {}, command, !serve,
        [&] { return session.motor_state(ns()); });
    std::thread control([&] {
        while (running.load())
        {
            const auto now = ns();
            cruise::Input input;
            input.vision_valid = input.imu_valid = true;
            input.vision_ns = input.imu_ns = now;
            session.step(input, now);
            camera.store(teleop::now_ms());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        session.stop();
    });
    std::thread network([&] { server.run(); });
    const auto wait_pwm = [&](bool on) {
        const auto start = teleop::now_ms();
        while (((left.load() != 0 || right.load() != 0) != on) && teleop::now_ms() - start < 200)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        assert((left.load() != 0 || right.load() != 0) == on);
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (serve)
    {
        signal(SIGTERM, stop); signal(SIGINT, stop);
        std::cout << "LISTEN " << port << std::endl;
        while (running.load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    else
    {
        {
            Client client(port);
            client.send_text("ARM_SPEED 300 300 300 5000 5000 0 2000 4000 0\n");
            assert(client.line() == "SPEED_ARMED 300 300 300 5000 5000 0 2000 4000 0");
            wait_pwm(true);
            client.send_text("CRUISE 1\n"); assert(client.line() == "ACK 1"); wait_pwm(true);
            client.send_text("GET_MOTOR 1\n");
            std::istringstream state(client.line());
            std::string verb; int seq, l, r, lc, rc, mode, power, age, lt, rt, lm, rm;
            assert(state >> verb >> seq >> l >> r >> lc >> rc >> mode >> power >> age >> lt >> rt >> lm >> rm);
            assert(verb == "MOTOR" && lt == 300 && rt == 300 && lm == 0 && rm == 0 && l > 0 && r > 0);
            client.send_text("DISARM\n"); assert(client.line() == "DISARMED"); wait_pwm(false);
            client.send_text("CRUISE 2\n"); assert(client.line().find("STOPPED") == 0); wait_pwm(false);
        }
        {
            Client client(port);
            client.send_text("ARM_SPEED 300 300 300 5000 5000 0 2000 4000 0\n");
            assert(client.line().find("SPEED_ARMED ") == 0);
            wait_pwm(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(450));
            wait_pwm(true); // 无CRUISE心跳也持续由板端控制。
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        wait_pwm(true); // TCP断开不停止自动巡航。
        {
            Client observer(port);
            observer.send_text("GET_MOTOR 2\n");
            assert(observer.line().find("MOTOR 2 ") == 0);
            wait_pwm(true); // 重连不调用neutral。
            observer.send_text("DISARM\n");
            assert(observer.line() == "DISARMED");
            wait_pwm(false);
        }
        for (const std::string bad : {"ARM_CRUISE 1400 2000 5000 4000 4000 0",
             "ARM_SPEED 900000 300 300 5000 5000 0 2000 4000 0",
             "ARM_SPEED 300 300 300 7001 5000 0 2000 4000 0",
             "ARM_SPEED 300 300 300 5000 5000 0 0 0 0",
             "ARM_SPEED 300 300 300 5000 5000 0 2000 4000 0 junk"})
        {
            Client client(port); client.send_text(bad + "\n");
            const auto rejected = client.line();
            assert(rejected.find("ERROR") == 0 || rejected.find("STOPPED") == 0); wait_pwm(false);
        }
        {
            Client client(port); client.send_text("ARM_MANUAL 7000 7000\nDRIVE 1 7000 -7000\n");
            assert(client.line() == "MANUAL_ARMED 7000 7000" && client.line() == "ACK 1");
            wait_pwm(true); assert(left.load() == 7000 && right.load() == -7000);
        }
        wait_pwm(false); // 断开连接后立即清零。
        running.store(false);
    }
    network.join(); control.join(); close(listener);
    assert(left.load() == 0 && right.load() == 0);
    if (!serve) std::cout << "PASS：速度协议、参数回显、反馈回传、旧协议拒绝、手动/停车门控。\n";
}
