// 使用真实电调模块和PWM驱动，仅把寄存器映射替换为内存，不访问/dev/mem。
// 电脑构建时用-D__LQ_ASSERT_HPP跳过SDK的平台专用检查；不定义__loongarch__。
#include "esc_pwm.hpp"
#include "lq_map_addr.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <stdexcept>

namespace
{
std::uint32_t registers[16]; // 四个独立PWM通道，各占16字节。
bool fail_mapping = false;
constexpr unsigned kSentinel = 0x12345678;
}

ls_reg32_addr_t LQ::memory_mapper::mmap_addr(ls_reg_base_t address)
{
    assert(address == 0x1611B020); // 必须仅操作PWM2，不能映射编码器PWM0/1。
    return fail_mapping ? nullptr : registers + 8;
}
void LQ::memory_mapper::unmap_addr(ls_reg32_addr_t address) { assert(address == registers + 8); }
void gpio_mux_set(gpio_pin_t pin, gpio_mux_mode_t mux)
{
    assert(pin == PIN_66 && mux == GPIO_MUX_ALT1);
    // 接通复用前，输出模式、周期及默认高电平脉宽必须准备完成。
    assert(registers[11] == (LS_PWM_CTRL_EN | LS_PWM_CTRL_INVERT));
    assert(registers[10] == PWM_CLK_FRE / 50 - 1);
    assert(registers[9] == PWM_CLK_FRE / 1000);
}

int main()
{
    std::fill(registers, registers + 16, kSentinel);
    {
        car::EscPwm esc;
        assert(esc.duty() == 500 && !esc.enabled());
        assert(esc.set_output(true) && esc.enabled() && esc.duty() == 600);
        assert(registers[9] == PWM_CLK_FRE / 50 * 600 / 10000); // 开启默认1.2ms。
        assert(esc.set_output(false) && !esc.enabled() && esc.duty() == 500);
        assert(esc.set_output(true, 750) && registers[9] == PWM_CLK_FRE / 50 * 750 / 10000);
        assert(esc.set_output(true, 1000) && registers[9] == PWM_CLK_FRE / 500);
        for (unsigned invalid : {0U, 499U, 1001U, 10000U, ~0U})
            assert(!esc.set_output(true, invalid) && esc.enabled() && esc.duty() == 1000 && registers[9] == PWM_CLK_FRE / 500);
        esc.reset();
        assert(!esc.enabled() && esc.duty() == 500 && registers[9] == PWM_CLK_FRE / 1000);
    }
    assert(registers[9] == 0 && !(registers[11] & LS_PWM_CTRL_EN));
    for (int index = 0; index < 16; ++index)
        if (index < 8 || index >= 12) assert(registers[index] == kSentinel);
    fail_mapping = true;
    bool rejected = false;
    try { car::EscPwm esc; }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
    std::cout << "PASS: IO66/PWM2 isolation, 50Hz, 1-2ms pulse, limits, reset, cleanup and failed mapping\n";
}
