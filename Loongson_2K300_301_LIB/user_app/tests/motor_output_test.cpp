// 运行真实MotorOutput，只替代底层寄存器类；不打开/dev/mem、不操作电机。
#define __LQ_REG_ATIM_PWM_HPP
#define __LQ_REG_GPIO_HPP
#include <cassert>
#include <chrono>
#include <iostream>
#include <vector>

constexpr int ATIM_PWM0_PIN81 = 0, ATIM_PWM1_PIN82 = 1, ATIM_PWM_POL_INV = 1;
constexpr int PIN_21 = 0, PIN_22 = 1, GPIO_MODE_OUT = 0, GPIO_LOW = 0, GPIO_HIGH = 1;
namespace
{
using Clock = std::chrono::steady_clock;
struct Event { bool direction; int pin, value; Clock::time_point time; };
std::vector<Event> events;
int duties[2] = {0, 0}, levels[2] = {0, 0};
}
class ls_atim_pwm
{
public:
    ls_atim_pwm(int pin, int, int, int) : pin_(pin) {}
    void atim_pwm_set_duty(unsigned value)
    {
        duties[pin_] = static_cast<int>(value);
        events.push_back({false, pin_, static_cast<int>(value), Clock::now()});
    }
private:
    int pin_;
};
class ls_gpio
{
public:
    ls_gpio(int pin, int) : pin_(pin) {}
    void gpio_level_set(int value)
    {
        // 改变任何方向前，两轮占空比必须均为0；重复写相同方向不受此限制。
        if (levels[pin_] != value) assert(duties[0] == 0 && duties[1] == 0);
        levels[pin_] = value;
        events.push_back({true, pin_, value, Clock::now()});
    }
private:
    int pin_;
};
#include "motor_output.hpp"

int main()
{
    car::MotorOutput motor;
    motor.set(800, 1200);
    assert(duties[0] == 1200 && duties[1] == 800);
    assert(levels[0] == GPIO_HIGH && levels[1] == GPIO_LOW);
    motor.set(0, 1200); // 左轮停止只清零GPIO82，右轮仍由GPIO81输出。
    assert(duties[0] == 1200 && duties[1] == 0);
    motor.set(800, 1200);
    const auto reverse = [&](int left, int right) {
        events.clear();
        motor.set(left, right);
        assert(events.size() >= 5);
        assert(!events[0].direction && events[0].value == 0);
        assert(!events[1].direction && events[1].value == 0);
        assert(events[2].direction);
        assert(events[2].time - events[1].time >= std::chrono::milliseconds(2));
        assert(duties[0] == std::abs(right) && duties[1] == std::abs(left));
    };
    reverse(800, -1200);
    assert(levels[0] == GPIO_LOW && levels[1] == GPIO_LOW);
    motor.set(0, 0); // 中间归零不能抹掉上一次非零方向。
    reverse(-1000, 600);
    assert(levels[0] == GPIO_HIGH && levels[1] == GPIO_HIGH);
    motor.set(0, 0);
    assert(duties[0] == 0 && duties[1] == 0);
    std::cout << "PASS: signed PWM mapping, zero-before-DIR and 2ms wait including neutral crossing\n";
}
