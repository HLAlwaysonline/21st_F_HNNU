#ifndef USER_APP_TELEOP_HPP
#define USER_APP_TELEOP_HPP

#include <atomic>
#include <cstdint>
#include <functional>

namespace teleop
{
// 同时运行摄像头预览和 TCP 遥控；仅显式 --teleop 启动。
// VH2 通过 IP 连接，无配对码；初始电机 PWM 为 0，须 ARM 并持续发送 DRIVE 心跳。
bool run_with_vision();

enum class CruiseAction { Stop, Arm, Heartbeat, Check };
// 回调返回稳定的ASCII拒绝原因；空指针表示接受。不会在网络线程运行PID。
// 仅Arm携带目标PWM、修正上限、KP×100；其他动作三参数均为0。
using CruiseCommand = std::function<const char*(CruiseAction, int, int, int)>;
int open_control_listener(); // 成功返回监听fd，由调用者关闭；先占端口，再初始化电机。
bool run_cruise_server(int listener, std::atomic<bool>& running,
    const std::atomic<std::int64_t>& camera_frame, CruiseCommand command, bool drive);
}

#endif
