#include "esc_pwm.hpp"
#include <stdexcept>

namespace car
{
static_assert(board::kEscPwmDutyMin <= board::kEscPwmDutyIdle &&
              board::kEscPwmDutyIdle <= board::kEscPwmDutyMax &&
              board::kEscPwmDutyMin <= board::kEscPwmDutyStart &&
              board::kEscPwmDutyStart <= board::kEscPwmDutyMax &&
              board::kEscPwmDutyMax <= PWM_DUTY_MAX, "invalid ESC duty range");

EscPwm::EscPwm()
    : pwm_(BOARD_ESC_PWM_PIN, board::kEscPwmFrequencyHz,
           board::kEscPwmDutyIdle, BOARD_ESC_PWM_POLARITY)
{
    if (!pwm_.pwm_ready()) throw std::runtime_error("ESC PWM initialization failed");
}

EscPwm::~EscPwm()
{
    if (pwm_.pwm_ready())
    {
        pwm_.pwm_set_duty(0);
        pwm_.pwm_disable();
    }
}

bool EscPwm::set_output(bool enabled, unsigned duty)
{
    if (duty < board::kEscPwmDutyMin || duty > board::kEscPwmDutyMax) return false;
    duty_ = enabled ? duty : board::kEscPwmDutyIdle;
    pwm_.pwm_set_duty(duty_);
    enabled_ = enabled;
    return true;
}

void EscPwm::reset() { set_output(false); }
}
