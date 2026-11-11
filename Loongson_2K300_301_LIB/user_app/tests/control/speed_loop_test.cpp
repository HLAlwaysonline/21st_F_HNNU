// 独立轮速闭环与真实TCP看门狗检查，不访问板端硬件。
#define TELEOP_TEST_BUILD
#include "../../communication/teleop.cpp"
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
        assert(line() == "VH2 READY 7000 300 CONTROL_AUTO_SPEED_GS_TEST_YAW_ANGLE BRAKE");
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
        assert(!session.speed_test(now, -0.1, {1000, 0, 0}));
        out = session.step(input, now += 5000000);
        assert(out.left_target_mps == -0.1 && left < 0 && right < 0);
        session.step(input, now += 55000000);
        assert(left == 0 && right == 0); // 调度失效仍停车。
        session.step(input, now += 5000000);
        assert(!session.speed_test(now, 0.5, {1000, 0, 0}));
        input.left_mps = std::numeric_limits<double>::quiet_NaN();
        out = session.step(input, now += 5000000);
        assert(out.status == cruise::Status::BadEncoder && left == 0 && right == 0);
    }
    {
        cruise::Config c; c.gyro_z_sign = -1;
        cruise::Controller controller(c);
        assert(controller.configure_speed_test(0.5, {1000, 0, 0}, 5000, 5000));
        cruise::Input input; input.imu_valid = true; input.imu_ns = 1000000000;
        input.gyro_z_dps = -12.5;
        auto out = controller.speed_test_step(input, input.imu_ns);
        assert(out.status == cruise::Status::Ready && out.yaw_valid && out.measured_yaw_dps == 12.5);
        input.imu_valid = false;
        out = controller.speed_test_step(input, input.imu_ns + 5000000);
        assert(out.status == cruise::Status::Ready && !out.yaw_valid); // 失去IMU只隐藏角速度，不中断独立调速。
    }
    {
        cruise::Config c; c.gyro_z_sign = 1; c.schedule.enabled = true;
        c.schedule.kp_high = 100; c.speed = {1000, 0, 0};
        int left = 0, right = 0;
        cruise::RemoteSession session(c, true, [&](int l, int r) { left = l; right = r; });
        cruise::Input input; input.imu_valid = true;
        std::uint64_t now = 1000000000; input.imu_ns = now;
        session.step(input, now); // 无视觉也能进入角速度测试。
        assert(!session.yaw_test(now, 0, 3, 0, c));
        input.gyro_z_dps = 10; input.deviation_px = std::numeric_limits<double>::quiet_NaN();
        input.imu_ns = now += 5000000;
        auto out = session.step(input, now);
        assert(out.status == cruise::Status::Ready && out.target_mps == 0 && out.turn_kp == 3);
        assert(out.left_target_mps == -0.03 && out.right_target_mps == 0.03);
        assert(left == -30 && right == 30); // 右转扰动产生左转纠正。
        assert(!session.fault(now));
        assert(!session.yaw_test(now, 20, 3, 0, c));
        input.gyro_z_dps = 0; input.imu_ns = now += 5000000;
        session.step(input, now); assert(left == 60 && right == -60);
        assert(!session.yaw_test(now, -20, 3, 0, c));
        input.imu_ns = now += 5000000;
        session.step(input, now); assert(left == -60 && right == 60);
        auto state = session.motor_state(now);
        assert(state.mode == cruise::MotorMode::YawTest && state.yaw_valid && state.target_yaw_dps == -20);
        assert(session.speed_test(now, 1, {1000, 0, 0})); // 不能在测试中切换控制模式。
        assert(session.yaw_test(now, 720.01, 3, 0, c));
        input.imu_valid = false; session.step(input, now += 5000000);
        assert(left == 0 && right == 0 && !session.motor_state(now).yaw_valid);
        input.imu_valid = true; input.imu_ns = now += 5000000;
        session.step(input, now);
        assert(!session.yaw_test(now, 0, 3, 0, c));
        assert(session.fault(now + 55000000)); assert(left == 0 && right == 0);
        session.stop();
        c.gyro_z_sign = 0;
        assert(session.yaw_test(now, 0, 3, 0, c));
        // 控制器只联调门控不会输出PWM。
        c.gyro_z_sign = -1;
        cruise::RemoteSession check(c, false, [&](int l, int r) { assert(!l && !r); });
        check.step(input, now); assert(!check.yaw_test(now, 0, 3, 0, c));
        input.gyro_z_dps = -10; input.imu_ns = now += 5000000;
        out = check.step(input, now); assert(out.measured_yaw_dps == 10 && out.turn_mps < 0);
        assert(!check.motor_state(now).powered);
    }
    {
        cruise::Config c;
        cruise::Controller controller(c);
        assert(controller.configure_speed_test(-7, {600, 12000, 0}, 7000, 7000));
        assert(!controller.configure_speed_test(-7.001, {600, 12000, 0}, 7000, 7000));
        assert(!controller.configure_speed_test(7.001, {600, 12000, 0}, 7000, 7000));
        c.target_mps = -0.1;
        assert(!cruise::valid_config(c)); // 巡航目标仍不开放负数。
    }
    {
        cruise::Config c;
        cruise::Controller controller(c);
        assert(controller.configure_speed_test(3.5, {1000, 0, 0}, 7000, 7000, 2));
        cruise::Input input;
        auto out = controller.speed_test_step(input, 1000000000);
        assert(out.left_target_mps == 5.5 && out.right_target_mps == 1.5);
        assert(controller.configure_speed_test(2.5, {1000, 0, 0}, 7000, 7000, 3));
        out = controller.speed_test_step(input, 1005000000);
        assert(out.left_pwm == 5500 && out.right_pwm == -500); // 更新目标保留两轮历史。
        assert(!controller.configure_speed_test(3.5, {1000, 0, 0}, 7000, 7000, 4));
        assert(!controller.configure_speed_test(3.5, {1000, 0, 0}, 7000, 7000, -4));
        assert(!controller.configure_speed_test(0, {1000, 0, 0}, 7000, 7000,
            std::numeric_limits<double>::quiet_NaN()));
        input.left_mps = input.right_mps = 0.5;
        out = controller.brake_step(input, 1010000000, 7000, 7000);
        assert(out.left_target_mps == 0 && out.right_target_mps == 0);
        assert(out.left_pwm <= 0 && out.right_pwm <= 0);
    }
    const int listener = teleop::make_listener(0, INADDR_LOOPBACK); assert(listener >= 0);
    sockaddr_in address{}; socklen_t size = sizeof(address);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) == 0);
    const int port = ntohs(address.sin_port);
    std::atomic<std::int64_t> camera{0}; // 全程没有摄像头帧。
    std::atomic<int> left{0}, right{0};
    cruise::Config config; config.schedule.enabled = true; config.gyro_z_sign = 1;
    cruise::RemoteSession session(config, true, [&](int l, int r) { left = l; right = r; });
    const auto command = [&](const teleop::ControlRequest& request) -> const char* {
        switch (request.action)
        {
        case teleop::CruiseAction::QuickStop: return session.quick_stop(ns());
        case teleop::CruiseAction::Stop: session.stop(); return nullptr;
        case teleop::CruiseAction::SpeedTest: return session.speed_test(ns(), request.speed_mmps / 1000.0, request.speed_gains, request.turn_mmps / 1000.0);
        case teleop::CruiseAction::YawTest: return session.yaw_test(ns(), request.yaw100 / 100.0, request.kp100 / 100.0, request.kd1000 / 1000.0, config);
        case teleop::CruiseAction::AngleTest: return session.angle_test(ns(), request.angle100 / 100.0, request.kp100 / 100.0,
            request.kd1000 / 1000.0, request.angle_kp100 / 100.0, request.rate_limit100 / 100.0, config);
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
            input.imu_valid = true; input.imu_ns = ns();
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
            client.send_text("SPEED_TEST 1000 1000 0 0 1500\n");
            assert(client.line() == "SPEED_TEST_ARMED 1000 1000 0 0 1500");
            for (int i = 0; i < 200 && right.load() >= 0; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            assert(left.load() > 0 && right.load() < 0);
            client.send_text("SPEED_TEST 500 1000 0 0\n");
            assert(client.line() == "SPEED_TEST_ARMED 500 1000 0 0");
            client.send_text("TEST_KEEP 1\n"); assert(client.line() == "ACK 1");
            client.send_text("GET_MOTOR_YAW 1\n"); assert(client.line().find(" 3 1 ") != std::string::npos);
            assert(client.line() == "YAW 1 1 0 0"); // 独立速度环也提供角速度遥测。
            client.send_text("SPEED_TEST -500 1000 0 0\n");
            assert(client.line() == "SPEED_TEST_ARMED -500 1000 0 0");
            for (int i = 0; i < 200 && (left.load() >= 0 || right.load() >= 0); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            assert(left.load() < 0 && right.load() < 0);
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
        {
            Client client(port); client.send_text("YAW_TEST 72000 300 0\n");
            assert(client.line() == "YAW_TEST_ARMED 72000 300 0"); wait_output(true);
            client.send_text("GET_MOTOR_YAW 1\n");
            assert(client.line().find(" 4 1 ") != std::string::npos);
            assert(client.line() == "YAW 1 1 72000 0");
            client.send_text("TEST_KEEP 1\n"); assert(client.line() == "ACK 1");
            std::this_thread::sleep_for(std::chrono::milliseconds(380));
            assert(client.line() == "STOPPED timeout"); wait_output(false);
            client.send_text("TEST_KEEP 2\n"); assert(client.line() == "STOPPED timeout");
            client.send_text("YAW_TEST -72000 300 0\n");
            assert(client.line() == "YAW_TEST_ARMED -72000 300 0"); wait_output(true);
        }
        wait_output(false);
        {
            Client client(port); client.send_text("ANGLE_TEST 9000 300 0 100 2000\n");
            assert(client.line() == "ANGLE_TEST_ARMED 9000 300 0 100 2000"); wait_output(true);
            client.send_text("GET_MOTOR_ANGLE 1\n");
            assert(client.line().find(" 4 1 ") != std::string::npos);
            assert(client.line() == "YAW 1 1 2000 0");
            assert(client.line() == "ANGLE 1 1 9000 0");
            client.send_text("TEST_KEEP 1\n"); assert(client.line() == "ACK 1");
            std::this_thread::sleep_for(std::chrono::milliseconds(380));
            assert(client.line() == "STOPPED timeout"); wait_output(false);
            client.send_text("TEST_KEEP 2\n"); assert(client.line() == "STOPPED timeout");
            client.send_text("ANGLE_TEST 0 300 0 100 2000\n");
            assert(client.line() == "ANGLE_TEST_ARMED 0 300 0 100 2000");
            client.send_text("DISARM\n"); assert(client.line() == "DISARMED");
        }
        {
            Client client(port); client.send_text("ANGLE_TEST -9000 300 0 100 2000\n");
            assert(client.line() == "ANGLE_TEST_ARMED -9000 300 0 100 2000"); wait_output(true);
        }
        wait_output(false);
        for (const auto& bad : {"ANGLE_TEST 36001 300 0 100 2000", "ANGLE_TEST 0 0 0 100 2000",
             "ANGLE_TEST 0 300 0 0 2000", "ANGLE_TEST 0 300 0 100 72001", "ANGLE_TEST 0 300 0 100 2000 extra"})
        {
            Client client(port); client.send_text(std::string(bad) + "\n");
            assert(client.line() == "ERROR angle_parameters"); wait_output(false);
        }
        for (const auto& bad : {"YAW_TEST 72001 300 0", "YAW_TEST -72001 300 0", "YAW_TEST 0 15001 0", "YAW_TEST 0 -1 0", "YAW_TEST 0 300 50001", "YAW_TEST 0 300 0 extra"})
        {
            Client client(port); client.send_text(std::string(bad) + "\n");
            assert(client.line() == "ERROR yaw_parameters"); wait_output(false);
        }
        for (const auto& bad : {"SPEED_TEST -7001 1000 0 0", "SPEED_TEST 7001 1000 0 0",
             "SPEED_TEST 0 0 0 0", "SPEED_TEST 500 1000 0 0 extra",
             "SPEED_TEST 3500 1000 0 0 4000", "SPEED_TEST 3500 1000 0 0 -4000",
             "SPEED_TEST 0 1000 0 0 7001", "SPEED_TEST 0 1000 0 0 1 extra"})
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
