#ifndef USER_APP_TAIL_LIGHTS_HPP
#define USER_APP_TAIL_LIGHTS_HPP

#include "board_config.hpp"
#include "lq_reg_gpio.hpp"
#include <array>

namespace car
{
// 灯光触发初值，使用现有控制偏差标尺；不是完整弯道分类，待实车标定。
constexpr double kCurveLightOnPx = 5.0;
constexpr double kCurveLightOffPx = 3.0;

// 运行层串行调用，与电机方向脚共享输出锁；不自行创建线程。
class TailLights
{
public:
    TailLights();
    ~TailLights();
    void update(bool cruising, double deviation_px);

private:
    std::array<ls_gpio, 4> pins_;
    bool cruising_ = false, curve_ = false;
};
}
#endif
