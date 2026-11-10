#include "tail_lights.hpp"
#include <cmath>

namespace car
{
TailLights::TailLights()
{
    const gpio_pin_t pins[] = {BOARD_CRUISE_LIGHT_PINS, BOARD_CURVE_LIGHT_PINS};
    for (std::size_t i = 0; i < pins_.size(); ++i)
    {
        // 先输入、预装熄灯电平，再输出，避免以默认低电平启用输出。
        pins_[i] = ls_gpio(pins[i], GPIO_MODE_IN);
        pins_[i].gpio_level_set(GPIO_HIGH);
        pins_[i].gpio_direction_set(GPIO_MODE_OUT);
    }
}

TailLights::~TailLights()
{
    for (auto& pin : pins_) pin.gpio_level_set(GPIO_HIGH);
}

void TailLights::update(bool cruising, double deviation_px)
{
    const double deviation = std::abs(deviation_px);
    const bool curve = cruising && std::isfinite(deviation) &&
        (curve_ ? deviation > kCurveLightOffPx : deviation >= kCurveLightOnPx);
    // 只在状态改变时写入，避免每5ms重复操作GPIO。
    if (cruising != cruising_)
        for (std::size_t i = 0; i < 2; ++i)
            pins_[i].gpio_level_set(cruising ? GPIO_LOW : GPIO_HIGH);
    if (curve != curve_)
        for (std::size_t i = 2; i < pins_.size(); ++i)
            pins_[i].gpio_level_set(curve ? GPIO_LOW : GPIO_HIGH);
    cruising_ = cruising;
    curve_ = curve;
}
}
