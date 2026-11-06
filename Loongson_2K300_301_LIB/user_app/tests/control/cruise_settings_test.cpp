// 真实控制器、配置文件和TCP协议；编码器与PWM使用内存，不访问硬件。
#define TELEOP_TEST_BUILD
#include "../../communication/teleop.cpp"
#include <cassert>
#include <array>
#include <csignal>
#include <fstream>
#include <sys/stat.h>

namespace
{
std::atomic<bool> running{true};
void stop(int) { running.store(false); }
std::uint64_t ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
cruise::Input sample(std::uint64_t now, double deviation)
{
    cruise::Input in; in.vision_valid = in.imu_valid = true;
    in.vision_ns = in.imu_ns = now; in.deviation_px = deviation;
    return in;
}
void near(double a, double b) { assert(std::abs(a-b) < 1e-9); }
class Client
{
public:
    explicit Client(int port)
    {
        fd = socket(AF_INET, SOCK_STREAM, 0); assert(fd >= 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        timeval timeout{2, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        assert(line() == "VH2 READY 5000 300 CONTROL_AUTO_SPEED_GS_TEST_YAW_ANGLE BRAKE");
    }
    ~Client() { close(fd); }
    void send_text(const std::string& s) { assert(send(fd, s.data(), s.size(), MSG_NOSIGNAL) == ssize_t(s.size())); }
    std::string line()
    {
        std::string text; char c;
        while (recv(fd, &c, 1, 0) == 1) { if (c == '\n') return text; text += c; }
        return text;
    }
    int fd;
};
}
int main(int argc, char** argv)
{
    assert(argc == 2 || argc == 3);
    const bool serve = argc == 3 && std::string(argv[1]) == "--serve";
    const std::string dir = argv[serve ? 2 : 1];
    mkdir(dir.c_str(), 0700);
    const auto path = dir + "/cruise_params.conf";
    cruise::Config config; config.gyro_z_sign = 1; config.schedule.enabled = true;
    if (!serve)
    {
        config.turn.kp = 2; config.schedule = {true, 10, 10, 30}; config.max_turn_mps = 2;
        cruise::Controller c(config);
        std::uint64_t now = 1000000000;
        for (double deviation : {-40., -30., -20., -10., 0., 10., 20., 30., 40.})
        {
            auto out = c.step(sample(now, deviation), now);
            const double expected = std::abs(deviation) <= 10 ? 2 : std::abs(deviation) >= 30 ? 10 : 6;
            near(out.turn_kp, expected);
            near(out.turn_mps, 0.001 * expected * deviation * config.vision_gain);
            now += 5000000;
        }
        const auto before = c.step(sample(now, 10-1e-5), now);
        const auto after = c.step(sample(now+5000000, 10+1e-5), now+5000000);
        assert(std::abs(before.turn_mps-after.turn_mps) < 1e-6);
        config.vision_gain = 7.25;
        assert(cruise::save_settings(path, config));
        cruise::Config loaded; loaded.gyro_z_sign = -1;
        assert(cruise::load_settings(path, loaded) && loaded.gyro_z_sign == -1);
        assert(cruise::settings_values(loaded) == cruise::settings_values(config));
        const auto original = cruise::settings_values(config);
        const auto legacy = original.substr(0, original.find_last_of(' '));
        { std::ofstream f(path); f << "CRUISE_TUNING 1 " << legacy << '\n'; }
        assert(cruise::load_settings(path, loaded) && loaded.vision_gain == 2);
        assert(cruise::save_settings(path, config) && cruise::load_settings(path, loaded));
        for (const auto gain : {"0", "-1", "2001"})
        {
            std::istringstream input(legacy + " " + gain);
            assert(!cruise::parse_settings(input, loaded) && loaded.vision_gain == 7.25);
        }
        for (const std::string& invalid : std::array<std::string,4>{{"300 300 300 5000 5000 0 2000 4000 0 200 500 2000",
              "300 300 300 5000 5000 0 2000 4000 0 300 2000 2000", "300 junk", original + " extra"}})
        {
            std::istringstream input(invalid); assert(!cruise::parse_settings(input, loaded));
            assert(cruise::settings_values(loaded) == original);
        }
        assert(!cruise::save_settings(dir+"/missing/params", config));
        { std::ofstream f(path); f << "CRUISE_TUNING 2 300 truncated\n"; }
        assert(!cruise::load_settings(path, loaded));
        unlink(path.c_str()); assert(cruise::load_settings(path, loaded));
    }
    assert(cruise::load_settings(path, config));
    std::atomic<int> left{0}, right{0};
    cruise::RemoteSession session(config, !serve, [&](int l,int r) { left=l;right=r; });
    const int listener = teleop::make_listener(0, INADDR_LOOPBACK); assert(listener >= 0);
    sockaddr_in address{}; socklen_t length = sizeof(address);
    assert(getsockname(listener,reinterpret_cast<sockaddr*>(&address),&length)==0);
    const int port = ntohs(address.sin_port);
    std::atomic<std::int64_t> camera{teleop::now_ms()};
    const auto command = [&](const teleop::ControlRequest& request) -> const char* {
        switch (request.action)
        {
        case teleop::CruiseAction::YawTest:
            return session.yaw_test(ns(), request.yaw100 / 100.0, request.kp100 / 100.0, request.kd1000 / 1000.0, config);
        case teleop::CruiseAction::AngleTest:
            return session.angle_test(ns(), request.angle100 / 100.0, request.kp100 / 100.0, request.kd1000 / 1000.0,
                request.angle_kp100 / 100.0, request.rate_limit100 / 100.0, config);
        case teleop::CruiseAction::Arm:
            assert(request.use_saved);
            return session.arm(ns(),config.target_mps,config.max_turn_mps,config.turn.kp,
                config.left_limit,config.right_limit,config.turn.kd,config.speed,config.schedule);
        case teleop::CruiseAction::QuickStop: return session.quick_stop(ns());
        case teleop::CruiseAction::Stop: session.stop();return nullptr;
        case teleop::CruiseAction::Check:return session.fault(ns());
        case teleop::CruiseAction::Heartbeat:return session.heartbeat();
        case teleop::CruiseAction::ArmManual:return session.arm_manual(request.left_limit,request.right_limit);
        case teleop::CruiseAction::ManualDrive:return session.manual_drive(request.left,request.right,ns());
        case teleop::CruiseAction::SpeedTest:return session.speed_test(ns(),request.speed_mmps/1000.0,request.speed_gains);
        }
        return "command";
    };
    teleop::ControlServer server(listener,running,camera,[](int,int){},command,!serve,
        [&]{return session.motor_state(ns());},[&]{return config;},[&](const cruise::Config& updated)->const char* {
            if(!cruise::save_settings(path,updated))return "persist";
            if(!session.configure(updated))return "busy";
            config=updated;return nullptr;
        });
    std::thread control([&] {
        while(running.load()) {const auto now=ns();session.step(sample(now,0),now);camera=teleop::now_ms();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));}
        session.stop();
    });
    std::thread network([&]{server.run();});
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    if(serve)
    {
        signal(SIGTERM,stop);signal(SIGINT,stop);
        std::cout<<"LISTEN "<<port<<std::endl;
        while(running.load())std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    else
    {
        const std::string values="400 500 300 1200 900 1 2000 4000 0 1000 500 2000 2000";
        {
            Client client(port);client.send_text("SET_TUNING "+values+"\n");
            assert(client.line()=="TUNING_SAVED 2 "+values);
            assert(left==0 && right==0); // 保存不启用输出。
            client.send_text("ARM_SAVED\n");assert(client.line()=="SCHEDULE_ARMED 2 "+values);
            client.send_text("SET_TUNING "+values+"\n");assert(client.line()=="TUNING_ERROR busy");
            client.send_text("GET_TUNING\n");assert(client.line()=="TUNING 2 "+values);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        {
            Client observer(port);observer.send_text("GET_MOTOR 1\n");
            assert(observer.line().find("MOTOR 1 ")==0);
            assert(left>0 && right>0); // 观察断线不影响自主巡航。
            observer.send_text("DISARM\n");assert(observer.line()=="DISARMED");assert(left==0&&right==0);
            observer.send_text("SET_TUNING 300 bad\n");assert(observer.line()=="TUNING_ERROR config");
        }
        cruise::Config restarted;restarted.gyro_z_sign=1;
        assert(cruise::load_settings(path,restarted));assert(cruise::settings_values(restarted)==values);
        running=false;
    }
    network.join();control.join();close(listener);
    assert(left==0&&right==0);
    if(!serve)std::cout<<"PASS：连续分段P、文件恢复/损坏拒绝、真实TCP保存/读回及自主巡航门控。\n";
}
