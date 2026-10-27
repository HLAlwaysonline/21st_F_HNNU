#ifndef USER_APP_GYRO_HPP
#define USER_APP_GYRO_HPP

#include "board_config.hpp"
#include <cstdint>
#include <mutex>
#include <string>

namespace gyro
{

// 一次成功采集的 LSM6DSR 样本。陀螺仪原始数据为 16 位有符号整数；
// 换算后的角速度单位为度/秒，加速度单位为 g。轴方向以芯片封装定义为准。
struct Sample
{
    std::uint64_t timestamp_ns = 0; // 基于单调时钟的时间戳，单位为纳秒
    std::int16_t gyro_raw[3] = {0, 0, 0}; // 依次为 X、Y、Z 轴角速度原始值
    std::int16_t accel_raw[3] = {0, 0, 0}; // 依次为 X、Y、Z 轴加速度原始值
    float gyro_dps[3] = {0.0f, 0.0f, 0.0f};
    float accel_g[3] = {0.0f, 0.0f, 0.0f};
};

// 通过 Linux 的 spidev 设备节点在用户空间访问 SPI。
// 板端内核须已注册该 SPI 设备，并配置独立的片选信号。
// 本类只负责传感器通信，不控制电机，也不管理或配置 TFT 屏幕。
class Lsm6dsr
{
public:
    Lsm6dsr();
    ~Lsm6dsr();

    Lsm6dsr(const Lsm6dsr&) = delete;
    Lsm6dsr& operator=(const Lsm6dsr&) = delete;

    // 使用为 IMU 实际创建的设备节点，例如 /dev/spidevX.Y。
    // SPI 固定使用模式 0，每个字为 8 位；默认时钟频率见 board_config.hpp。
    bool open(const std::string& device_path, std::uint32_t speed_hz = board::kImuSpiSpeedHz);
    void close();

    // 检查 WHO_AM_I，将加速度计量程设为 ±2 g、陀螺仪量程设为 ±2000 度/秒；
    // 两者输出数据率均为 833 Hz，并启用数据更新锁定和寄存器地址自动递增。
    bool initialize();

    // SPI 读写出错，或本次轮询未同时获得新的陀螺仪和加速度计数据时返回 false。
    // 返回 false 时保留 out 的原有内容。
    bool read_sample(Sample& out);

    bool is_open() const;
    bool is_initialized() const;
    std::string last_error() const;

private:
    bool configure_spidev_locked(std::uint32_t speed_hz);
    bool transfer_locked(const std::uint8_t* tx, std::uint8_t* rx,
                         std::uint32_t length);
    bool read_register_locked(std::uint8_t reg, std::uint8_t& value);
    bool read_registers_locked(std::uint8_t first_reg, std::uint8_t* values,
                               std::uint32_t length);
    bool write_register_locked(std::uint8_t reg, std::uint8_t value);
    bool fail_locked(const std::string& message);
    void close_locked();

    mutable std::mutex mutex_;
    int fd_;
    std::uint32_t speed_hz_;
    bool initialized_;
    std::string last_error_;
};

} // 陀螺仪命名空间结束

#endif
