#ifndef USER_APP_MPU6050_HPP
#define USER_APP_MPU6050_HPP

#include "gyro.hpp"
#include <array>
#include <cstddef>

namespace gyro
{

// 无新数据与通信失败分别处理；只有成功时才更新调用方的样本。
enum class ReadStatus { Ok, NoData, Error };

// 当前硬件为 MPU6050，使用标准 Linux I²C 设备节点。
// 后续改用 SPI 时须更换支持 SPI 的芯片，上层继续使用 gyro::Sample。
// 不控制电机；由调用方负责把样本副本安全地发布给视觉和控制线程。
class Mpu6050
{
public:
    Mpu6050() = default;
    ~Mpu6050();
    Mpu6050(const Mpu6050&) = delete;
    Mpu6050& operator=(const Mpu6050&) = delete;

    // 总线路径必须按实际接线传入；地址为 AD0 决定的七位地址 0x68 或 0x69。
    // 总线频率由板端内核配置，本接口不会把 I²C 引脚改成其他复用功能。
    bool open(const std::string& bus_path, std::uint8_t address = board::kImuI2cAddress);
    void close();

    // 检查身份并复位；角速度 ±2000 度/秒、加速度 ±2 g、输出率 1 kHz。
    // 陀螺仪低通为 98 Hz，器件手册标称滤波延迟为 2.8 毫秒。
    // 复位和稳定等待会阻塞，只能在启动准备阶段调用。
    bool initialize();

    // 小车完全静止且电机无输出时调用；默认采集 500 组新数据。
    // 采样轮询截止时间为 5 秒，内核调用仍可能阻塞更久；样本数支持 100～2000。
    // 运动检测只用于排除明显晃动，
    // 无法证明车辆绝对静止，例如匀速绕竖直轴旋转仍可能通过检测。
    // 校准失败后保持“未校准”，调用方不得进入自动行驶状态。
    bool calibrate(std::size_t sample_count = 500);

    // 轴方向沿用芯片坐标；按安装方向在控制接入处确定轴映射与转向正负。
    // 原始值保持不变；gyro_dps 在校准成功后扣除零偏，accel_g 未做零偏校准。
    // 时间戳为主机读取完成时的单调时钟时间，并非芯片采样时刻。
    // 返回 NoData 或 Error 时，out 保留原内容，调用方须结合状态和数据年龄使用。
    ReadStatus read_sample(Sample& out);

    bool is_open() const;
    bool is_initialized() const;
    bool is_calibrated() const;
    std::array<float, 3> bias_dps() const;
    std::string last_error() const;

private:
    bool read_registers_locked(std::uint8_t reg, std::uint8_t* data,
                               std::uint16_t length);
    bool write_register_locked(std::uint8_t reg, std::uint8_t value);
    ReadStatus read_sample_locked(Sample& out);
    bool fail_locked(const std::string& message);
    void close_locked();

    mutable std::mutex mutex_;
    int fd_ = -1;
    std::uint8_t address_ = board::kImuI2cAddress;
    bool initialized_ = false;
    bool calibrated_ = false;
    std::array<float, 3> bias_dps_{};
    std::string last_error_;
};

} // 陀螺仪命名空间结束

#endif
