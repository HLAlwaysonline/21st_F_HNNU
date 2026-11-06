// Native-only protocol / watchdog test. No GPIO, PWM or camera libraries linked.
// g++ -std=c++14 -pthread -Iuser_app/communication -Iuser_app/control -Iuser_app/hardware user_app/tests/communication/teleop_test.cpp user_app/control/cruise_control.cpp user_app/control/cruise_settings.cpp -o /home/hl/05_AI/01_codex/03_Data/teleop_test
// /tmp/teleop_test --serve 0 : loopback fake server, prints LISTEN <port>, no motor hardware.
#define TELEOP_TEST_BUILD
#include "../../communication/teleop.cpp"
#include <cassert>
#include <csignal>
#include <utility>
#include <vector>

namespace
{
std::atomic<bool> serving{true};
void stop(int) { serving.store(false); }

int port_of(int listener)
{
    sockaddr_in address{};
    socklen_t length = sizeof(address);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&address), &length) == 0);
    return ntohs(address.sin_port);
}

class Client
{
public:
    explicit Client(int port)
    {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        assert(fd >= 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
        timeval timeout{2, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    }
    ~Client() { if (fd >= 0) close(fd); }
    void send_text(const std::string& message)
    {
        assert(send(fd, message.data(), message.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(message.size()));
    }
    std::string line()
    {
        std::string result;
        char byte;
        while (recv(fd, &byte, 1, 0) == 1)
        {
            if (byte == '\n') return result;
            result += byte;
        }
        return result;
    }
    void hangup() { close(fd); fd = -1; }
    int fd;
};

void await_output(std::atomic<int>& left, std::atomic<int>& right, int l, int r)
{
    const auto start = teleop::now_ms();
    while ((left.load() != l || right.load() != r) && teleop::now_ms() - start < 200)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    assert(left.load() == l && right.load() == r);
}
} // namespace

int main(int argc, char** argv)
{
    const int probe = socket(AF_INET, SOCK_STREAM, 0);
    assert(probe >= 0 && teleop::configure_control_socket(probe));
    for (const auto& option : std::vector<std::pair<int, int>>{
            {TCP_NODELAY, 1}, {TCP_KEEPIDLE, 3}, {TCP_KEEPINTVL, 1},
            {TCP_KEEPCNT, 3}, {TCP_USER_TIMEOUT, 5000}})
    {
        int value = 0;
        socklen_t size = sizeof(value);
        assert(getsockopt(probe, IPPROTO_TCP, option.first, &value, &size) == 0);
        assert(value == option.second);
    }
    int enabled = 0;
    socklen_t size = sizeof(enabled);
    assert(getsockopt(probe, SOL_SOCKET, SO_KEEPALIVE, &enabled, &size) == 0 && enabled == 1);
    close(probe);
    const bool serve = argc == 3 && std::string(argv[1]) == "--serve";
    const int requested_port = serve ? std::stoi(argv[2]) : 0;
    assert(requested_port >= 0 && requested_port <= 65535);
    const int listener = teleop::make_listener(static_cast<std::uint16_t>(requested_port), INADDR_LOOPBACK);
    assert(listener >= 0);
    const int port = port_of(listener);
    std::atomic<std::int64_t> camera{teleop::now_ms()};
    std::atomic<int> left{0}, right{0};
    teleop::ControlServer server(listener, serving, camera, [&](int l, int r) {
        if (serve && (left.load() != l || right.load() != r))
            std::cout << "OUTPUT " << l << ' ' << r << std::endl;
        left.store(l);
        right.store(r);
    });
    std::thread worker([&] { server.run(); });
    if (serve)
    {
        signal(SIGINT, stop);
        signal(SIGTERM, stop);
        std::cout << "LISTEN " << port << std::endl;
        while (serving.load())
        {
            camera.store(teleop::now_ms());
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        worker.join();
        close(listener);
        return 0;
    }

    // Malformed ARM cannot arm, fragmented messages and combinations preserve sequence.
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        await_output(left, right, 0, 0);
        client.send_text("DRIVE 1 600 600\n");
        assert(client.line() == "ERROR disarmed");
        await_output(left, right, 0, 0);
    }
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        client.send_text("ARM wrong\n");
        assert(client.line() == "ERROR syntax");
        await_output(left, right, 0, 0);
    }
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        camera.store(teleop::now_ms());
        client.send_text("AR");
        client.send_text("M\nDRIVE 1 700 350\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 1");
        await_output(left, right, 700, 350);

        // Second controller must not take ownership or stop the first controller.
        Client busy(port);
        assert(busy.line() == "ERROR busy");
        await_output(left, right, 700, 350);

        // 超时不能丢弃半行TCP数据，否则剩余字节会被误判为畸形命令。
        client.send_text("DRI");
        const auto start = teleop::now_ms();
        assert(client.line() == "STOPPED timeout");
        assert(teleop::now_ms() - start < 450);
        await_output(left, right, 0, 0);
        client.send_text("VE 2 700 700\nDRIVE 3 800 800\n");
        assert(client.line() == "STOPPED timeout");
        assert(client.line() == "STOPPED timeout");
        await_output(left, right, 0, 0);
        camera.store(teleop::now_ms());
        // 连接仍可用，但只有新的显式ARM后才能恢复输出。
        client.send_text("ARM\nDRIVE 4 500 250\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 4");
        await_output(left, right, 500, 250);
        client.send_text("DISARM\nDRIVE 5 900 900\n");
        assert(client.line() == "DISARMED");
        assert(client.line() == "STOPPED disarmed");
        await_output(left, right, 0, 0);
        client.send_text("ARM\nDRIVE 6 200 200\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 6");
        await_output(left, right, 200, 200);
        client.hangup();
        await_output(left, right, 0, 0);
    }
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        camera.store(teleop::now_ms());
        client.send_text("ARM\nDRIVE 1 -500 500\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 1");
        await_output(left, right, -500, 500);
        camera.store(teleop::now_ms() - 1001);
        assert(client.line() == "STOPPED camera");
        await_output(left, right, 0, 0);
        client.send_text("DRIVE 2 900 900\n");
        assert(client.line() == "STOPPED camera");
        await_output(left, right, 0, 0);
        camera.store(teleop::now_ms());
        client.send_text("ARM\nDRIVE 2 500 500\nDISARM\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 2");
        assert(client.line() == "DISARMED");
        await_output(left, right, 0, 0);
        client.send_text("ARM\nDRIVE 3 500 500\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 3");
        client.hangup();
        await_output(left, right, 0, 0);
    }
    const std::string bad[] = {
        "DRIVE 1 70000 0\n", "DRIVE 1 0 -5001\n", "DRIVE 1 2 3 junk\n",
        "DRIVE 18446744073709551616 2 3\n", std::string(1100, 'x') + "\n",
        "DRIVE 0 0 0\n", "DRIVE 1 0.1 0\n"};
    for (const auto& message : bad)
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        camera.store(teleop::now_ms());
        client.send_text("ARM\nDRIVE 1 500 500\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 1");
        client.send_text(message);
        assert(client.line().compare(0, 6, "ERROR ") == 0);
        await_output(left, right, 0, 0);
    }
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        camera.store(teleop::now_ms());
        client.send_text("ARM\nDRIVE 8 5000 -5000\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 8");
        await_output(left, right, 5000, -5000);
        client.send_text("DRIVE 8 100 100\n");
        assert(client.line() == "ERROR sequence");
        await_output(left, right, 0, 0);
    }
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        camera.store(teleop::now_ms() - 1001);
        client.send_text("ARM\n");
        assert(client.line() == "ERROR camera_unavailable");
        await_output(left, right, 0, 0);
    }
    {
        Client client(port);
        assert(client.line() == "VH2 READY 5000 300");
        camera.store(teleop::now_ms());
        client.send_text("ARM\nDRIVE 1 500 500\n");
        assert(client.line() == "ARMED");
        assert(client.line() == "ACK 1");
        await_output(left, right, 500, 500);
        serving.store(false);
        worker.join();
        await_output(left, right, 0, 0);
    }
    close(listener);
    // 验证巡航能力公布及可选旧CRUISE消息分发；自主运行另由真实控制器测试覆盖。
    const int cruise_listener = teleop::make_listener(0, INADDR_LOOPBACK);
    assert(cruise_listener >= 0);
    const int cruise_port = port_of(cruise_listener);
    serving.store(true); camera.store(teleop::now_ms());
    std::atomic<bool> cruise_output{false};
    teleop::ControlServer cruise_server(cruise_listener, serving, camera, [](int, int) {},
        [&](const teleop::ControlRequest& request) -> const char* {
            if (request.action == teleop::CruiseAction::Arm)
                assert(request.speed_mmps == 1500 && request.turn_mmps == 400 && request.kp100 == 650 && request.kd1000 == 50 &&
                       request.left_limit == 1700 && request.right_limit == 1800);
            if (request.action == teleop::CruiseAction::Stop) cruise_output.store(false);
            if (request.action == teleop::CruiseAction::Heartbeat) cruise_output.store(true);
            return nullptr;
        }, false);
    std::thread cruise_worker([&] { cruise_server.run(); });
    {
        Client client(cruise_port);
        assert(client.line() == "VH2 READY 5000 300 CONTROL_AUTO_SPEED_CHECK");
        assert(!cruise_output.load());
        client.send_text("ARM_SPEED 1500 400 650 1700 1800 50 2000 4000 0\n");
        assert(client.line() == "SPEED_ARMED 1500 400 650 1700 1800 50 2000 4000 0" && !cruise_output.load());
        client.send_text("CRUISE 1\n");
        assert(client.line() == "ACK 1" && cruise_output.load());
        client.send_text("DISARM\n");
        assert(client.line() == "DISARMED" && !cruise_output.load());
    }
    serving.store(false); cruise_worker.join(); close(cruise_listener);
    // 电调独立接口：范围、畸形输入、停车/断连/看门狗回默认；不依赖摄像头或轮子ARM。
    const int esc_listener = teleop::make_listener(0, INADDR_LOOPBACK);
    assert(esc_listener >= 0);
    serving.store(true);
    std::atomic<unsigned> esc_duty{500};
    std::atomic<bool> esc_enabled{false};
    std::atomic<int> esc_left{0}, esc_right{0};
    const teleop::EscPwmControl esc_control{
        [&] { return teleop::EscPwmState{esc_enabled.load(), esc_duty.load()}; },
        [&](bool enabled, unsigned duty) {
            esc_enabled.store(enabled); esc_duty.store(enabled ? duty : 500); return true;
        }};
    teleop::ControlServer esc_server(esc_listener, serving, camera,
        [&](int left, int right) { esc_left.store(left); esc_right.store(right); }, {}, false, {}, {}, {},
        esc_control);
    std::thread esc_worker([&] { esc_server.run(); });
    const auto esc_status = [](bool enabled, unsigned duty) {
        return "ESC_PWM 50 500 1000 600 " + std::to_string(enabled) + " " + std::to_string(duty);
    };
    {
        Client client(port_of(esc_listener));
        assert(client.line() == "VH2 READY 5000 300 ESC");
        assert(client.line() == esc_status(false, 500));
        for (unsigned duty : {500U, 750U, 1000U})
        {
            client.send_text("SET_ESC 1 " + std::to_string(duty) + "\nGET_ESC\n");
            assert(client.line() == esc_status(true, duty));
            assert(client.line() == esc_status(true, duty) && esc_duty.load() == duty && esc_enabled.load());
        }
        for (const char* invalid : {"499", "1001", "0", "-500", "nan", "7.5", "750 extra", "18446744073709551616"})
        {
            client.send_text(std::string("SET_ESC 1 ") + invalid + "\n");
            assert(client.line() == "ESC_ERROR range" && esc_duty.load() == 1000);
        }
        for (const char* invalid : {"SET_ESC 2 600\n", "SET_ESC 600\n", "SET_ESC -1 600\n"})
        {
            client.send_text(invalid);
            assert(client.line() == "ESC_ERROR range" && esc_duty.load() == 1000);
        }
        client.send_text("SET_ESC 0 600\nDISARM\n");
        assert(client.line() == esc_status(false, 500) && !esc_enabled.load());
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        // 同一条急停必须同时关闭负压并将两轮PWM归零。
        camera.store(teleop::now_ms());
        client.send_text("ARM\nDRIVE 1 700 650\nSET_ESC 1 600\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "ARMED");
        assert(client.line() == "ACK 1" && client.line() == esc_status(true, 600));
        assert(esc_left.load() == 700 && esc_right.load() == 650 && esc_enabled.load());
        client.send_text("DISARM\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        assert(esc_left.load() == 0 && esc_right.load() == 0 && !esc_enabled.load() && esc_duty.load() == 500);
        camera.store(teleop::now_ms());
        client.send_text("ARM\nSET_ESC 1 750\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "ARMED");
        assert(client.line() == esc_status(true, 750));
        assert(client.line() == esc_status(false, 500) && client.line() == "STOPPED timeout");
        client.send_text("SET_ESC 1 900\n");
        assert(client.line() == esc_status(true, 900));
        client.hangup();
        for (int retry = 0; esc_duty.load() != 500 && retry < 100; ++retry)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(esc_duty.load() == 500 && !esc_enabled.load());
    }
    {
        Client client(port_of(esc_listener));
        assert(client.line() == "VH2 READY 5000 300 ESC" && client.line() == esc_status(false, 500));
        client.send_text("SET_ESC 1 1000\n");
        assert(client.line() == esc_status(true, 1000));
        serving.store(false); esc_worker.join();
        assert(esc_duty.load() == 500 && !esc_enabled.load());
    }
    close(esc_listener);
    // 无参数主程序只接入视觉和负压；没有轮子回调时，协议也必须拒绝ARM。
    const int only_listener = teleop::make_listener(0, INADDR_LOOPBACK);
    assert(only_listener >= 0);
    serving.store(true);
    teleop::ControlServer only_server(only_listener, serving, camera, {}, {}, false, {}, {}, {}, esc_control);
    std::thread only_worker([&] { only_server.run(); });
    {
        Client client(port_of(only_listener));
        assert(client.line() == "VH2 READY 5000 300 ESC_ONLY");
        assert(client.line() == esc_status(false, 500));
        client.send_text("SET_ESC 1 600\n");
        assert(client.line() == esc_status(true, 600));
        client.send_text("ARM\n");
        assert(client.line() == "ERROR motion_disabled");
        assert(!esc_enabled.load() && esc_duty.load() == 500);
    }
    serving.store(false); only_worker.join(); close(only_listener);
    // 真实板端协议计时：负压领先1秒，不阻塞急停、关闭负压和断连处理。
    const int lead_listener = teleop::make_listener(0, INADDR_LOOPBACK);
    assert(lead_listener >= 0);
    serving.store(true);
    camera.store(teleop::now_ms());
    std::atomic<int> starts{0};
    std::atomic<std::int64_t> started_ms{0};
    std::atomic<bool> reject_start{false};
    cruise::Config saved;
    teleop::ControlServer lead_server(lead_listener, serving, camera, [](int, int) {},
        [&](const teleop::ControlRequest& request) -> const char* {
            if (request.action == teleop::CruiseAction::Arm)
            {
                if (reject_start.load()) return "imu";
                started_ms.store(teleop::now_ms());
                starts.fetch_add(1);
                esc_left.store(600); esc_right.store(600);
            }
            if (request.action == teleop::CruiseAction::Stop) { esc_left.store(0); esc_right.store(0); }
            return nullptr;
        }, false, [] { return cruise::MotorState{}; }, [&] { return saved; },
        [](const cruise::Config&) -> const char* { return nullptr; }, esc_control);
    std::thread frames([&] {
        while (serving.load())
        {
            camera.store(teleop::now_ms());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    std::thread lead_worker([&] { lead_server.run(); });
    const auto hello = [&](Client& client) {
        assert(client.line() == "VH2 READY 5000 300 CONTROL_AUTO_SPEED_GS_TEST_YAW_ANGLE_CHECK ESC_LEAD BRAKE");
        assert(client.line() == esc_status(false, 500));
    };
    const auto enable_pressure = [&](Client& client) {
        client.send_text("SET_ESC 1 600\n");
        assert(client.line() == esc_status(true, 600));
    };
    {
        Client client(port_of(lead_listener)); hello(client);
        client.send_text("ARM_SAVED\n"); // 未开负压，保持直接启动。
        assert(client.line().compare(0, 17, "SCHEDULE_ARMED 2 ") == 0 && starts.load() == 1);
        client.send_text("DISARM\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        enable_pressure(client);
        const auto requested_ms = teleop::now_ms();
        client.send_text("ARM_SAVED\n");
        assert(client.line() == "CRUISE_WAIT_PRESSURE 1000");
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        assert(starts.load() == 1 && esc_enabled.load() && esc_left.load() == 0 && esc_right.load() == 0);
        client.send_text("GET_ESC\n");
        assert(client.line() == esc_status(true, 600));
        assert(client.line().compare(0, 17, "SCHEDULE_ARMED 2 ") == 0);
        assert(starts.load() == 2 && started_ms.load() - requested_ms >= 1000 && esc_enabled.load());
        client.send_text("DISARM\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        enable_pressure(client);
        client.send_text("ARM_SPEED 1500 400 650 1700 1800 50 2000 4000 0\n");
        assert(client.line() == "CRUISE_WAIT_PRESSURE 1000");
        client.send_text("DISARM\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        assert(starts.load() == 2 && !esc_enabled.load() && esc_left.load() == 0);
        enable_pressure(client);
        client.send_text("ARM_SAVED\n");
        assert(client.line() == "CRUISE_WAIT_PRESSURE 1000");
        client.send_text("SET_ESC 0 600\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "STOPPED pressure");
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        assert(starts.load() == 2 && !esc_enabled.load());
        enable_pressure(client);
        reject_start.store(true);
        client.send_text("ARM_SAVED\n");
        assert(client.line() == "CRUISE_WAIT_PRESSURE 1000");
        assert(client.line() == esc_status(false, 500) && client.line() == "STOPPED imu");
        assert(starts.load() == 2 && !esc_enabled.load());
        reject_start.store(false);
        enable_pressure(client);
        client.send_text("ARM_SAVED\n");
        assert(client.line() == "CRUISE_WAIT_PRESSURE 1000");
        client.hangup();
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        assert(starts.load() == 2 && !esc_enabled.load());
    }
    {
        Client client(port_of(lead_listener)); hello(client);
        enable_pressure(client);
        client.send_text("ARM_SAVED\n");
        assert(client.line() == "CRUISE_WAIT_PRESSURE 1000");
        serving.store(false); lead_worker.join(); frames.join();
        assert(starts.load() == 2 && !esc_enabled.load() && esc_left.load() == 0 && esc_right.load() == 0);
    }
    close(lead_listener);
    // 真正的RemoteSession与TCP服务串联：停车不依赖上位机继续发心跳。
    const int brake_listener = teleop::make_listener(0, INADDR_LOOPBACK);
    assert(brake_listener >= 0);
    auto ns = [] { return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count()); };
    cruise::Config brake_config; brake_config.gyro_z_sign = 1;
    cruise::RemoteSession braking(brake_config, true, [&](int l, int r) { left = l; right = r; });
    std::atomic<bool> brake_running{true};
    std::atomic<double> wheel_left{0.6}, wheel_right{-0.4};
    std::thread samples([&] {
        while (brake_running.load())
        {
            const auto t = ns(); cruise::Input input;
            input.imu_valid = input.vision_valid = true; input.imu_ns = input.vision_ns = t;
            input.left_mps = wheel_left.load(); input.right_mps = wheel_right.load();
            braking.step(input, t);
            camera = teleop::now_ms();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    teleop::ControlServer brake_server(brake_listener, brake_running, camera, {},
        [&](const teleop::ControlRequest& request) -> const char* {
            switch (request.action)
            {
            case teleop::CruiseAction::Stop: braking.stop(); return nullptr;
            case teleop::CruiseAction::QuickStop:
                assert(!esc_enabled.load() && esc_duty.load() == 500); // 关闭负压必须早于启动制动。
                return braking.quick_stop(ns());
            case teleop::CruiseAction::ArmManual: return braking.arm_manual(request.left_limit, request.right_limit);
            case teleop::CruiseAction::ManualDrive: return braking.manual_drive(request.left, request.right, ns());
            case teleop::CruiseAction::Check: return braking.fault(ns());
            default: return "unsupported";
            }
        }, true, [&] { return braking.motor_state(ns()); }, {}, {}, esc_control);
    std::thread brake_network([&] { brake_server.run(); });
    auto begin_brake = [&](Client& client) {
        assert(client.line() == "VH2 READY 5000 300 CONTROL_AUTO_SPEED ESC_LEAD BRAKE");
        assert(client.line() == esc_status(false, 500));
        client.send_text("ARM_MANUAL 500 700\nSET_ESC 1 600\nDRIVE 1 400 -400\n");
        assert(client.line() == esc_status(false, 500) && client.line() == "MANUAL_ARMED 500 700");
        assert(client.line() == esc_status(true, 600) && client.line() == "ACK 1");
        client.send_text("BRAKE\nCRUISE 99\nARM_MANUAL 500 700\n");
        assert(client.line() == esc_status(false, 500));
        for (int i = 0; i < 3; ++i) assert(client.line() == "STOPPING");
        const auto start = teleop::now_ms();
        while ((left.load() >= 0 || right.load() <= 0) && teleop::now_ms() - start < 200)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(left.load() < 0 && right.load() > 0 && !esc_enabled.load());
    };
    {
        Client client(port_of(brake_listener)); begin_brake(client);
        wheel_left = wheel_right = 0;
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        assert(left.load() == 0 && right.load() == 0);
    }
    wheel_left = 0.6; wheel_right = -0.4;
    {
        Client client(port_of(brake_listener)); begin_brake(client); client.hangup();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        assert(braking.motor_state(ns()).mode == cruise::MotorMode::Stopping && !esc_enabled.load());
        wheel_left = wheel_right = 0;
        const auto start = teleop::now_ms();
        while (braking.motor_state(ns()).mode != cruise::MotorMode::Stopped && teleop::now_ms() - start < 300)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(!esc_enabled.load() && left.load() == 0 && right.load() == 0);
    }
    wheel_left = 0.6; wheel_right = -0.4;
    {
        Client client(port_of(brake_listener)); begin_brake(client);
        assert(client.line() == esc_status(false, 500) && client.line() == "STOPPED stop_timeout");
        assert(left.load() == 0 && right.load() == 0);
    }
    {
        Client client(port_of(brake_listener)); begin_brake(client);
        client.send_text("DISARM\n"); // 保留立即撤销输出的独立入口。
        assert(client.line() == esc_status(false, 500) && client.line() == "DISARMED");
        assert(left.load() == 0 && right.load() == 0);
    }
    brake_running = false; brake_network.join(); samples.join(); close(brake_listener);
    std::cout << "PASS: arm, fragmentation, watchdog, exclusive owner, validation, sequence, shutdown; ESC limits, malformed input, disarm, timeout and disconnect reset\n";
}
