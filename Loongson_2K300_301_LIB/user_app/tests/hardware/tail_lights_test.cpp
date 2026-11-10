// 真实尾灯和GPIO驱动，只有寄存器映射替换为内存，不访问板卡。
#include "tail_lights.hpp"
#include "lq_map_addr.hpp"
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>

namespace
{
alignas(4) std::array<unsigned char, 64> gpio;
std::array<std::uint32_t, 7> mux;
constexpr int pins[] = {76, 83, 24, 23};
void check(bool high)
{
    for (int i = 0; i < 4; ++i)
    {
        const int pin = pins[i];
        assert(!(gpio[LS_GPIO_OEN_OFF(pin)] & BIT(pin % 8)));
        assert(bool(gpio[LS_GPIO_O_OFF(pin)] & BIT(pin % 8)) == high);
        assert(((mux[pin / 16] >> (pin % 16 * 2)) & 3U) == GPIO_MUX_GPIO);
    }
}
}

ls_reg32_addr_t LQ::memory_mapper::mmap_addr(ls_reg_base_t address)
{
    if (address == 0x16104000) return reinterpret_cast<ls_reg32_addr_t>(gpio.data());
    assert(address >= LS_GPIO_REUSE_ADDR && address <= LS_GPIO_REUSE_ADDR + 24);
    return mux.data() + (address - LS_GPIO_REUSE_ADDR) / 4;
}
void LQ::memory_mapper::unmap_addr(ls_reg32_addr_t) {}

int main()
{
    gpio.fill(0x5a);
    mux.fill(0xaaaaaaaa);
    const auto original = gpio;
    auto allowed = std::array<unsigned char, 64>{};
    for (int pin : pins)
    {
        allowed[LS_GPIO_OEN_OFF(pin)] |= BIT(pin % 8);
        allowed[LS_GPIO_O_OFF(pin)] |= BIT(pin % 8);
    }
    {
        car::TailLights lights;
        check(false);
        lights.update(false, 0); check(false); // 停车优先，即使偏差在范围内也不能亮。
        lights.update(false, 30); check(false);
        lights.update(true, 0); check(true);
        lights.update(true, 14.999); check(true);
        lights.update(true, 15); check(true);
        lights.update(true, 15.001); check(false);
        lights.update(true, 15); check(true);
        lights.update(true, -15); check(true);
        lights.update(true, -15.001); check(false);
        lights.update(true, -14.999); check(true);
        lights.update(false, -15); check(false);
        lights.update(true, -15); check(true);
        lights.update(true, -20); check(false);
        lights.update(true, std::numeric_limits<double>::quiet_NaN()); check(false);
        lights.update(true, std::numeric_limits<double>::infinity()); check(false);
        lights.update(true, 0); check(true);
    }
    check(false); // 退出时所有灯熄灭，GPIO保持输出低。
    for (std::size_t i = 0; i < gpio.size(); ++i)
        assert(((gpio[i] ^ original[i]) & ~allowed[i]) == 0); // 电机/编码器等相邻位保持。
    std::cout << "PASS: all pins 76/83/24/23 high at absolute deviation <=15, low above15, both signs and boundaries, stop priority, restart, NaN, cleanup and GPIO isolation\n";
}
