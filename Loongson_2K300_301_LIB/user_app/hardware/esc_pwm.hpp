#ifndef USER_APP_ESC_PWM_HPP
#define USER_APP_ESC_PWM_HPP

#include "board_config.hpp"
#include "lq_reg_pwm.hpp"

namespace car
{
// 构造后输出待机脉宽，负压默认关闭；不做电调解锁或油门标定。
class EscPwm
{
public:
    EscPwm();
    ~EscPwm();
    bool set_output(bool enabled, unsigned duty = board::kEscPwmDutyStart); // 单位0.01%，越界拒绝。
    unsigned duty() const { return duty_; }
    bool enabled() const { return enabled_; }
    void reset(); // 关闭负压，持续输出待机PWM。

private:
    ls_pwm pwm_;
    unsigned duty_ = board::kEscPwmDutyIdle;
    bool enabled_ = false;
};
}

#endif
