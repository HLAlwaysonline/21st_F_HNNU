#ifndef USER_APP_TELEOP_HPP
#define USER_APP_TELEOP_HPP

#include <atomic>
#include <cstdint>
#include <functional>
#include "cruise_control.hpp"
#include "cruise_profiles.hpp"

namespace teleop
{
// 默认入口仅视觉+负压；显式 --teleop 才初始化并开放两轮手动控制。
// VH2 通过 IP 连接，无配对码；初始电机 PWM 为 0，须 ARM 并持续发送 DRIVE 心跳。
bool run_with_vision(bool motor_control = true);

enum class CruiseAction { Stop, Arm, Heartbeat, Check, ArmManual, ManualDrive, SpeedTest, YawTest, AngleTest, QuickStop };
// 回调返回稳定的ASCII拒绝原因；空指针表示接受。不会在网络线程运行PID。
struct ControlRequest
{
    explicit ControlRequest(CruiseAction value) : action(value) {}
    CruiseAction action;
    int speed_mmps = 0, turn_mmps = 0, kp100 = 300, kd1000 = 0;
    cruise::PidGains speed_gains{2000, 4000, 0};
    int left_limit = board::kMotorPwmMax, right_limit = board::kMotorPwmMax;
    int left = 0, right = 0;
    int yaw100 = 0;
    int angle100 = 0, angle_kp100 = 100, rate_limit100 = 2000;
    bool use_saved = false; // 新协议启动只采用板端已保存的完整参数。
    std::uint64_t settings_revision = 0; // 车机二次确认的版本，0为现有上位机入口。
};
using CruiseCommand = std::function<const char*(const ControlRequest&)>;
using MotorRead = std::function<cruise::MotorState()>;
using SettingsRead = std::function<cruise::Config()>;
using SettingsWrite = std::function<const char*(const cruise::Config&)>;
struct EscPwmState
{
    bool enabled;
    unsigned duty;
};
struct EscPwmControl
{
    std::function<EscPwmState()> read;
    std::function<bool(bool, unsigned)> write;
};
int open_control_listener(); // 成功返回监听fd，由调用者关闭；先占端口，再初始化电机。
bool run_cruise_server(int listener, std::atomic<bool>& running,
    const std::atomic<std::int64_t>& camera_frame, CruiseCommand command, bool drive, MotorRead read_motor,
    SettingsRead read_settings = {}, SettingsWrite write_settings = {}, EscPwmControl esc = {},
    cruise::ProfileAccess profiles = {}, std::function<bool()> local_start = {});
}

#endif
