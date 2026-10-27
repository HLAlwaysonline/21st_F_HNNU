#include "esc_pwm.hpp"
#include <stdexcept>

namespace car
{
static_assert(board::kEscPwmDutyMin <= board::kEscPwmDutyDefault &&
              board::kEscPwmDutyDefault <= board::kEscPwmDutyMax &&
              board::kEscPwmDutyMax <= PWM_DUTY_MAX, "invalid ESC duty range");

EscPwm::EscPwm()
    : pwm_(BOARD_ESC_PWM_PIN, board::kEscPwmFrequencyHz,
           board::kEscPwmDutyDefault, BOARD_ESC_PWM_POLARITY)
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

bool EscPwm::set_duty(unsigned duty)
{
    if (duty < board::kEscPwmDutyMin || duty > board::kEscPwmDutyMax) return false;
    pwm_.pwm_set_duty(duty);
    duty_ = duty;
    return true;
}

void EscPwm::reset() { set_duty(board::kEscPwmDutyDefault); }
}
