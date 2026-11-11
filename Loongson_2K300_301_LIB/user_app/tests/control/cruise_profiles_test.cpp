// 无硬件：档位文件、三按键菜单及真实TCP服务；可供Qt集成测试连接。
#define TELEOP_TEST_BUILD
#include "../../communication/teleop.cpp"
#include "hmi_menu.hpp"
#include <cassert>
#include <csignal>
#include <fstream>
#include <mutex>

namespace
{
std::atomic<bool> running{true};
std::atomic<bool> screen_edit{false};
void quit(int) { running = false; }
void edit(int) { screen_edit = true; }
std::uint64_t ns() { return static_cast<std::uint64_t>(teleop::now_ms()) * 1000000; }
}
int main(int argc, char** argv)
{
    assert(argc >= 2);
    const bool serve = std::string(argv[1]) == "--serve";
    assert(!serve || argc == 3);
    const std::string path = std::string(argv[serve ? 2 : 1]) + "/gears.conf";
    cruise::Profiles profiles;
    profiles.current.control.gyro_z_sign = -1;
    profiles.current.control.schedule.enabled = true;
    profiles.current.control.vision_gain = 7.25;
    for (auto& gear : profiles.gears) gear.values = profiles.current;
    assert(cruise::load_profiles(path, profiles));
    if (!serve)
    {
        const auto initial = profiles;
        auto p = profiles.current;
        p.extra = {{7000, 1, 650, 250, 2200, 4400, 3, -9000, 350, 4, 120, 3000, 700}};
        p.control.left_limit = p.control.right_limit = 7000;
        assert(cruise::profile_valid(p));
        p.extra[0] = 7001;
        assert(!cruise::profile_valid(p));
        p.extra[0] = 7000;
        p.control.target_mps = .45;
        p.control.vision_gain = 20;
        std::istringstream input(cruise::profile_values(p));
        auto parsed = profiles.current;
        assert(cruise::parse_profile(input, parsed));
        assert(parsed.extra == p.extra && parsed.control.vision_gain == 20);
        assert(!cruise::change_profiles(profiles, cruise::ProfileAction::Save, 1, 1, p));
        assert(cruise::selected_matches(profiles));
        assert(cruise::save_profiles(path, profiles));
        auto restored = initial;
        assert(cruise::load_profiles(path, restored));
        assert(cruise::profiles_reply(restored) == cruise::profiles_reply(profiles));
        assert(restored.current.control.gyro_z_sign == -1);
        assert(restored.current.control.vision_gain == 20);
        // V1整档无视觉比例，全部按原固定2.0迁移，不能把手动PWM读成比例。
        auto legacy = cruise::profile_values(p);
        auto controls = cruise::settings_values(p.control);
        const auto gain_start = controls.find_last_of(' ');
        legacy.erase(gain_start, controls.size() - gain_start);
        { std::ofstream out(path); out << "CRUISE_GEARS 1 2 1 5\n" << legacy << '\n';
          for (int i = 0; i < 5; ++i) out << "1 " << legacy << '\n'; }
        auto migrated = initial;
        assert(cruise::load_profiles(path, migrated) && migrated.current.control.vision_gain == 2);
        for (const auto& gear : migrated.gears)
            assert(gear.values.control.vision_gain == 2 && gear.values.extra == p.extra);
        assert(std::string(cruise::change_profiles(profiles, cruise::ProfileAction::Select, 2, 1, p)) == "changed");
        assert(!cruise::change_profiles(profiles, cruise::ProfileAction::Select, 2, 2, p));
        assert(!cruise::selected_matches(profiles));
        assert(!cruise::change_profiles(profiles, cruise::ProfileAction::Add, 0, 3, p));
        assert(profiles.gears.size() == 6 && !profiles.gears.back().calibrated);
        auto edited = profiles.current;
        edited.control.target_mps = .6;
        assert(!cruise::change_profiles(profiles, cruise::ProfileAction::Update, 0, profiles.revision, edited));
        assert(!cruise::change_profiles(profiles, cruise::ProfileAction::Select, 1, profiles.revision, p));
        assert(profiles.current.control.target_mps == .45); // 选已标定档完整恢复存档。
        assert(cruise::profile_values(profiles.current) == cruise::profile_values(p));
        assert(profiles.gears[0].values.control.target_mps == .45);
        assert(cruise::selected_matches(profiles));
        assert(!cruise::save_profiles(path + "/missing", profiles));
        const auto before = cruise::profiles_reply(profiles);
        { std::ofstream out(path); out << "CRUISE_GEARS 2 5 1 5\ntruncated\n"; }
        assert(!cruise::load_profiles(path, profiles));
        assert(before == cruise::profiles_reply(profiles));
        unlink(path.c_str()); profiles = initial;
    }
    cruise::RemoteSession session(profiles.current.control, false, [](int l, int r) { assert(!l && !r); });
    std::mutex gate;
    cruise::ProfileAccess access{
        [&] { std::lock_guard<std::mutex> lock(gate); return profiles; },
        [&](cruise::ProfileAction action, std::size_t id, std::uint64_t revision, const cruise::Profile& p) -> const char* {
            std::lock_guard<std::mutex> lock(gate);
            if (session.motor_state(ns()).mode != cruise::MotorMode::Stopped) return "busy";
            auto next = profiles;
            if (const char* reason = cruise::change_profiles(next, action, id, revision, p)) return reason;
            if (!session.configure(next.current.control)) return "busy";
            if (!cruise::save_profiles(path, next)) { session.configure(profiles.current.control); return "persist"; }
            profiles = next; return nullptr;
        }};
    if (!serve)
    {
        int started = 0;
        hmi::Menu menu(access, [&](std::uint64_t rev) { assert(rev == profiles.revision); ++started; });
        menu.key(hmi::Key::Ok); assert(!started);
        menu.key(hmi::Key::Ok); assert(started == 1); // 未标定档也能以当前合法参数启动。
        auto values = profiles.current;
        assert(!access.write(cruise::ProfileAction::Save, 1, profiles.revision, values));
        menu.key(hmi::Key::Ok); assert(started == 1);
        menu.key(hmi::Key::Ok); assert(started == 2); // 二次确认。
        menu.key(hmi::Key::Ok);
        assert(!access.write(cruise::ProfileAction::Save, 1, profiles.revision, values));
        menu.key(hmi::Key::Ok); assert(started == 2); // 确认期间另一端改动，必须重新确认。
        menu.key(hmi::Key::Down); menu.key(hmi::Key::Down); menu.key(hmi::Key::Ok);
        assert(menu.page() == hmi::Page::Gears);
        menu.key(hmi::Key::Down); menu.key(hmi::Key::Ok);
        assert(profiles.selected == 2 && !cruise::selected_matches(profiles));
        menu.key(hmi::Key::Back);
        menu.key(hmi::Key::Down); menu.key(hmi::Key::Down); menu.key(hmi::Key::Down); menu.key(hmi::Key::Ok);
        assert(menu.page() == hmi::Page::Speed);
        menu.key(hmi::Key::Ok); menu.key(hmi::Key::Up); menu.key(hmi::Key::Ok); // 留下未保存草稿。
        const auto revision = profiles.revision;
        assert(!access.write(cruise::ProfileAction::Save, 2, revision, values)); // 另一端改动。
        for (int i = 0; i < 7; ++i) menu.key(hmi::Key::Down);
        menu.key(hmi::Key::Ok); // 旧草稿SAVE必须拒绝。
        assert(profiles.revision == revision + 1);
        assert(profiles.current.control.vision_gain == 7.25);
        assert(menu.lines().back().find("changed") != std::string::npos);
    }
    const int listener = teleop::make_listener(0, INADDR_LOOPBACK); assert(listener >= 0);
    sockaddr_in addr{}; socklen_t size = sizeof(addr);
    assert(getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &size) == 0);
    std::atomic<std::int64_t> camera{teleop::now_ms()};
    std::atomic<bool> local_start{false}, pressure{false};
    std::atomic<unsigned> duty{500};
    const auto command = [&](const teleop::ControlRequest& request) -> const char* {
        std::lock_guard<std::mutex> lock(gate);
        const auto& c = profiles.current.control;
        switch (request.action)
        {
        case teleop::CruiseAction::QuickStop: return session.quick_stop(ns());
        case teleop::CruiseAction::Stop: session.stop(); return nullptr;
        case teleop::CruiseAction::Check: return session.fault(ns());
        case teleop::CruiseAction::Heartbeat: return session.heartbeat();
        case teleop::CruiseAction::Arm:
            if (request.settings_revision && request.settings_revision != profiles.revision) return "gear_changed";
            if (!cruise::profile_valid(profiles.current)) return "config";
            return session.arm(ns(), c.target_mps, c.max_turn_mps, c.turn.kp,
                c.left_limit, c.right_limit, c.turn.kd, c.speed, c.schedule);
        default: return "test_unsupported";
        }
    };
    teleop::ControlServer server(listener, running, camera, [](int,int){}, command, false,
        [&] { return session.motor_state(ns()); }, [&] { return access.read().current.control; },
        [](const cruise::Config&) -> const char* { return "revision_required"; },
        {[&] { return teleop::EscPwmState{pressure.load(), duty.load()}; },
         [&](bool enabled, unsigned value) { pressure = enabled; duty = enabled ? value : 500; return true; }},
        access, [&] { return local_start.exchange(false); });
    std::thread control([&] {
        while (running.load())
        {
            cruise::Input in; in.imu_valid = in.vision_valid = true; in.imu_ns = in.vision_ns = ns();
            session.step(in, ns()); camera = teleop::now_ms();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    std::thread network([&] { server.run(); });
    if (serve)
    {
        signal(SIGINT, quit); signal(SIGTERM, quit);
        signal(SIGUSR1, edit); // 集成检查模拟车机的独立保存入口，不在生产程序提供此信号。
        std::cout << "LISTEN " << ntohs(addr.sin_port) << std::endl;
        while (running.load())
        {
            if (screen_edit.exchange(false))
            {
                const auto before = access.read();
                auto values = before.current;
                values.control.target_mps = before.current.control.target_mps == .75 ? .76 : .75;
                values.extra[0] = 777;
                assert(!access.write(cruise::ProfileAction::Save, 1, before.revision, values));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    else
    {
        const int fd = socket(AF_INET, SOCK_STREAM, 0); assert(fd >= 0);
        assert(connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        timeval timeout{2,0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        const auto line = [&] {
            std::string result; char c;
            while (recv(fd, &c, 1, 0) == 1 && c != '\n') result += c;
            return result;
        };
        const auto send_text = [&](std::string text) { assert(send(fd, text.data(), text.size(), MSG_NOSIGNAL) == ssize_t(text.size())); };
        assert(line() == "VH2 READY 7000 300 CONTROL_AUTO_SPEED_GS_TEST_YAW_ANGLE_CHECK ESC_LEAD GEARS BRAKE");
        assert(line().find("ESC_PWM ") == 0);
        send_text("GET_GEARS\n"); assert(line().find("GEARS 2 ") == 0); assert(line().find("GEAR_VALUES 2 ") == 0);
        send_text("ARM_SAVED 999\n");
        auto stale_start = line();
        if (stale_start.find("ESC_PWM ") == 0) stale_start = line(); // 停车同时回告负压已关闭。
        assert(stale_start == "STOPPED gear_changed");
        assert(session.motor_state(ns()).mode == cruise::MotorMode::Stopped);
        send_text("GEAR_SAVE 1 999 " + cruise::profile_values(profiles.current) + "\n");
        assert(line() == "GEAR_ERROR changed"); line(); line();
        send_text("SET_TUNING 300 bad\n"); assert(line() == "TUNING_ERROR revision_required");
        send_text("GEAR_ADD " + std::to_string(profiles.revision) + "\n"); line(); line();
        assert(access.read().gears.size() == 6);
        close(fd);
        auto current = access.read();
        assert(!access.write(cruise::ProfileAction::Select, 3, current.revision, current.current));
        assert(!cruise::selected_matches(access.read())); // 屏幕入口也不要求保存档位。
        local_start = true;
        for (int i = 0; i < 100 && session.motor_state(ns()).mode != cruise::MotorMode::Cruise; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        assert(session.motor_state(ns()).mode == cruise::MotorMode::Cruise); // 屏幕本地入口复用巡航服务。
        std::this_thread::sleep_for(std::chrono::milliseconds(350));
        assert(session.motor_state(ns()).mode == cruise::MotorMode::Cruise); // 不依赖PC心跳。
        current = access.read();
        assert(std::string(access.write(cruise::ProfileAction::Select, 1, current.revision, current.current)) == "busy");
        running = false;
    }
    network.join(); control.join(); close(listener);
    std::cout << "PASS profiles/menu/TCP\n";
}
