// 独立轮速闭环与真实TCP看门狗检查，不访问板端硬件。
#define TELEOP_TEST_BUILD
#include "../src/teleop.cpp"
#include <cassert>
#include <csignal>

namespace
{
std::atomic<bool> running{true};
void stop(int) { running = false; }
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
        fd = socket(AF_INET, SOCK_STREAM, 0); assert(fd >= 0);
        sockaddr_in address{}; address.sin_family = AF_INET;
        address.sin_port = htons(port); address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
        timeval timeout{2, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        assert(line() == "VH2 READY 5000 300 CONTROL_AUTO_SPEED_GS_TEST");
    }
    ~Client() { close(fd); }
    void send_text(const std::string& value)
    { assert(send(fd, value.data(), value.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(value.size())); }
    std::string line()
    {
        std::string value; char c;
        while (recv(fd, &c, 1, 0) == 1) { if (c == '\n') return value; value += c; }
        return value;
    }
    int fd = -1;
};
}
int main(int argc, char** argv)
{
    const bool serve = argc == 2 && std::string(argv[1]) == "--serve";
    {
        cruise::Config config; // Z方向未确认，也没有视觉/IMU；独立调速仍可使用。
        int left = 0, right = 0;
        cruise::RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
        cruise::Input input;
        std::uint64_t now = 1000000000;
        session.step(input, now);
        assert(!session.speed_test(now, 0.5, {1000, 0, 0}));
        auto out = session.step(input, now += 5000000);
        assert(out.status == cruise::Status::Ready && left == 500 && right == 500);
        input.deviation_px = input.gyro_z_dps = std::numeric_limits<double>::quiet_NaN();
        session.step(input, now += 5000000);
        assert(left == 500 && right == 500); // 视觉/IMU无效不影响此环。
        assert(!session.speed_test(now, 0, {1000, 0, 0}));
        input.left_mps = input.right_mps = 0.2;
        out = session.step(input, now += 5000000);
        assert(out.left_target_mps == 0 && left == -200 && right == -200);
        assert(session.motor_state(now).mode == cruise::MotorMode::SpeedTest);
        assert(!session.fault(now)); // 不能因缺少视觉或IMU停车。
        assert(session.speed_test(now, -0.1, {1000, 0, 0}));
        session.step(input, now += 25000000);
        assert(left == 0 && right == 0); // 调度失效仍停车。
        session.step(input, now += 5000000);
        assert(!session.speed_test(now, 0.5, {1000, 0, 0}));
        input.left_mps = std::numeric_limits<double>::quiet_NaN();
        out = session.step(input, now += 5000000);
        assert(out.status == cruise::Status::BadEncoder && left == 0 && right == 0);
    }
    const int listener = teleop::make_listener(0, INADDR_LOOPBACK); assert(listener >= 0);
    sockaddr_in address{}; socklen_t size = sizeof(address);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) == 0);
    const int port = ntohs(address.sin_port);
    std::atomic<std::int64_t> camera{0}; // 全程没有摄像头帧。
    std::atomic<int> left{0}, right{0};
    cruise::Config config; config.schedule.enabled = true;
    cruise::RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
    const auto command = [&](const teleop::ControlRequest& request) -> const char* {
        switch (request.action)
        {
        case teleop::CruiseAction::Stop: session.stop(); return nullptr;
        case teleop::CruiseAction::SpeedTest: return session.speed_test(ns(), request.speed_mmps / 1000.0, request.speed_gains);
        case teleop::CruiseAction::Check: return session.fault(ns());
        case teleop::CruiseAction::Heartbeat: return session.heartbeat();
        default: return "mode";
        }
    };
    teleop::ControlServer server(listener, running, camera, [](int, int) {}, command, true,
        [&] { return session.motor_state(ns()); }, [&] { return config; },
        [&](const cruise::Config& updated) -> const char* {
            if (!session.configure(updated)) return "busy";
            config = updated; return nullptr;
        });
    std::thread worker([&] {
        while (running.load())
        {
            cruise::Input input;
            session.step(input, ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        session.stop();
    });
    std::thread network([&] { server.run(); });
    const auto wait_output = [&](bool on) {
        const auto start = teleop::now_ms();
        while ((bool(left.load() || right.load()) != on) && teleop::now_ms() - start < 250)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        assert(bool(left.load() || right.load()) == on);
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    if (serve)
    {
        signal(SIGINT, stop); signal(SIGTERM, stop);
        std::cout << "LISTEN " << port << std::endl;
        while (running.load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    else
    {
        {
            Client client(port);
            client.send_text("SPEED_TEST 500 1000 0 0\n");
            assert(client.line() == "SPEED_TEST_ARMED 500 1000 0 0"); wait_output(true);
            client.send_text("TEST_KEEP 1\n"); assert(client.line() == "ACK 1");
            client.send_text("GET_MOTOR 1\n"); assert(client.line().find(" 3 1 ") != std::string::npos);
            client.send_text("SPEED_TEST 0 1000 0 0\n");
            assert(client.line() == "SPEED_TEST_ARMED 0 1000 0 0"); wait_output(false);
            client.send_text("SPEED_TEST 500 1000 0 0\n");
            assert(client.line() == "SPEED_TEST_ARMED 500 1000 0 0"); wait_output(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(380));
            assert(client.line() == "STOPPED timeout"); wait_output(false);
            client.send_text("TEST_KEEP 2\n"); assert(client.line() == "STOPPED timeout"); wait_output(false);
        }
        {
            Client client(port); client.send_text("SPEED_TEST 500 1000 0 0\n");
            assert(client.line().find("SPEED_TEST_ARMED") == 0); wait_output(true);
        }
        wait_output(false); // 断连不保留调速输出。
        for (const auto& bad : {"SPEED_TEST -1 1000 0 0", "SPEED_TEST 7001 1000 0 0",
             "SPEED_TEST 0 0 0 0", "SPEED_TEST 500 1000 0 0 extra"})
        {
            Client client(port); client.send_text(std::string(bad) + "\n");
            assert(client.line() == "ERROR test_parameters"); wait_output(false);
        }
        running = false;
    }
    network.join(); worker.join(); close(listener);
    assert(left == 0 && right == 0);
    if (!serve) std::cout << "PASS：无视觉/IMU轮速闭环、零速制动、反馈失效、TCP超时、断连与参数拒绝。\n";
}
