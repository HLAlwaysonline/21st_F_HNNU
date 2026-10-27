#ifndef USER_APP_ESC_PWM_HPP
#define USER_APP_ESC_PWM_HPP

#include "board_config.hpp"
#include "lq_reg_pwm.hpp"

namespace car
{
// 构造后输出默认脉宽；仅调占空比，不做电调解锁或油门标定。
class EscPwm
{
public:
    EscPwm();
    ~EscPwm();
    bool set_duty(unsigned duty); // 单位0.01%，越界拒绝，保留原输出。
    unsigned duty() const { return duty_; }
    void reset(); // 恢复board中定义的默认值，仍持续输出PWM。

private:
    ls_pwm pwm_;
    unsigned duty_ = board::kEscPwmDutyDefault;
};
}

#endif
