#ifndef USER_APP_TAIL_LIGHTS_HPP
#define USER_APP_TAIL_LIGHTS_HPP

#include "board_config.hpp"
#include "lq_reg_gpio.hpp"
#include <array>

namespace car
{
// 用户指定：控制偏差绝对值严格大于15像素时亮，等于或小于15时灭。
constexpr double kCurveLightThresholdPx = 15.0;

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
