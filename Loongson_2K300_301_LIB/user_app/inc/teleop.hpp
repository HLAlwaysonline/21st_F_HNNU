#ifndef USER_APP_TELEOP_HPP
#define USER_APP_TELEOP_HPP

namespace teleop
{
// 同时运行摄像头预览和 TCP 遥控；仅显式 --teleop 启动。
// 初始电机 PWM 为 0，客户端须 ARM，并持续发送 DRIVE 心跳。
bool run_with_vision();
}

#endif
