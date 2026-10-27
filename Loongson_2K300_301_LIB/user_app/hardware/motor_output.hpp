#ifndef USER_APP_MOTOR_OUTPUT_HPP
#define USER_APP_MOTOR_OUTPUT_HPP

#include "board_config.hpp"
#include "lq_reg_atim_pwm.hpp"
#include "lq_reg_gpio.hpp"
#include <chrono>
#include <cstdlib>
#include <thread>

namespace car
{
//========电机输出类=========
class MotorOutput
    {
    public:
        MotorOutput()
            // 左右电机整组线已互换；编码器和各物理轮的前进极性保持不变。
            : left_pwm_(BOARD_LEFT_MOTOR_PWM_PIN, board::kMotorPwmFrequencyHz, 0, BOARD_MOTOR_PWM_POLARITY),
            right_pwm_(BOARD_RIGHT_MOTOR_PWM_PIN, board::kMotorPwmFrequencyHz, 0, BOARD_MOTOR_PWM_POLARITY),
            left_dir_(BOARD_LEFT_MOTOR_DIR_PIN, GPIO_MODE_OUT), right_dir_(BOARD_RIGHT_MOTOR_DIR_PIN, GPIO_MODE_OUT)
        {
            left_dir_.gpio_level_set(board::kLeftMotorForwardHigh ? GPIO_HIGH : GPIO_LOW);
            right_dir_.gpio_level_set(board::kRightMotorForwardHigh ? GPIO_HIGH : GPIO_LOW);
            set(0, 0);
        }

        ~MotorOutput() { set(0, 0); }

        void set(int left, int right)
        {
            const bool reversing = (left * previous_left_ < 0) || (right * previous_right_ < 0);
            if (reversing)
            {
                left_pwm_.atim_pwm_set_duty(0);
                right_pwm_.atim_pwm_set_duty(0);
                // 反向前至少经过一个完整 PWM 周期，避免有占空比时切方向。
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            // 停车只把占空比归零，不在仍有 PWM 时改变方向脚。
            if (left != 0) left_dir_.gpio_level_set((left > 0) == board::kLeftMotorForwardHigh ? GPIO_HIGH : GPIO_LOW);
            if (right != 0) right_dir_.gpio_level_set((right > 0) == board::kRightMotorForwardHigh ? GPIO_HIGH : GPIO_LOW);
            left_pwm_.atim_pwm_set_duty(static_cast<unsigned>(std::abs(left)));
            right_pwm_.atim_pwm_set_duty(static_cast<unsigned>(std::abs(right)));
            // 经过0也保留上次非零方向，避免下一拍反向时漏掉断PWM等待。
            if (left != 0) previous_left_ = left;
            if (right != 0) previous_right_ = right;
        }

    private:
        ls_atim_pwm left_pwm_, right_pwm_;
        ls_gpio left_dir_, right_dir_;
        int previous_left_ = 0, previous_right_ = 0;
    };
} // 车辆硬件命名空间结束
#endif
