#ifndef USER_APP_CRUISE_HPP
#define USER_APP_CRUISE_HPP

#include "board_config.hpp"

namespace cruise
{
// 默认只联调，实际 PWM 始终为零；动力模式必须显式确认 Z 轴方向为 +1 或 -1。
// 方向系数的定义：芯片 Z 轴角速度乘系数后，车体右转为正。
// 2026-10-21实测并经用户确认：车体右转时原Z为负；网络连接/程序启动不自动行驶。
bool run_with_vision(bool drive = false, int gyro_z_sign = board::kDefaultGyroZSign);
}
#endif
