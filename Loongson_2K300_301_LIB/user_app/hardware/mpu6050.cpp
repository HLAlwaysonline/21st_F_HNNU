#include "mpu6050.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <linux/i2c.h>
#include <linux/i2c-dev.h>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>

namespace gyro
{
namespace
{
constexpr std::uint8_t kWhoAmI = 0x75;
constexpr std::uint8_t kExpectedId = 0x68;
constexpr std::uint8_t kPowerManagement1 = 0x6B;
constexpr std::uint8_t kInterruptStatus = 0x3A;
constexpr float kGyroLsbPerDps = 16.4f;
constexpr float kAccelLsbPerG = 16384.0f;
constexpr float kMaximumCalibrationStddevDps = 1.0f;
using Clock = std::chrono::steady_clock;

std::int16_t signed_word(std::uint8_t high, std::uint8_t low)
{
    const std::int32_t word = (static_cast<std::int32_t>(high) << 8) | low;
    return static_cast<std::int16_t>(word >= 0x8000 ? word - 0x10000 : word);
}
} // 匿名命名空间结束

Mpu6050::~Mpu6050()
{
    close();
}

bool Mpu6050::open(const std::string& bus_path, std::uint8_t address)
{
    std::lock_guard<std::mutex> lock(mutex_);
    close_locked();
    last_error_.clear();
    if (bus_path.empty() || (address != 0x68 && address != 0x69))
        return fail_locked("请指定 I²C 总线路径及七位地址 0x68 或 0x69");

    fd_ = ::open(bus_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0)
        return fail_locked("打开 " + bus_path + " 失败：" + std::strerror(errno));

    // 普通地址选择会拒绝已由内核驱动占用的地址，不强行争用器件。
    unsigned long functions = 0;
    if (ioctl(fd_, I2C_FUNCS, &functions) < 0 ||
        !(functions & I2C_FUNC_I2C))
    {
        close_locked();
        return fail_locked("该设备节点不支持组合 I²C 事务");
    }
    if (ioctl(fd_, I2C_SLAVE, static_cast<unsigned long>(address)) < 0)
    {
        const std::string error = std::strerror(errno);
        close_locked();
        return fail_locked("设置 MPU6050 地址失败：" + error);
    }
    address_ = address;
    return true;
}

void Mpu6050::close_locked()
{
    if (fd_ >= 0)
        ::close(fd_);
    fd_ = -1;
    initialized_ = false;
    calibrated_ = false;
    bias_dps_.fill(0.0f);
}

void Mpu6050::close()
{
    std::lock_guard<std::mutex> lock(mutex_);
    close_locked();
}

bool Mpu6050::read_registers_locked(std::uint8_t reg, std::uint8_t* data,
                                   std::uint16_t length)
{
    // 寄存器地址写入和读取在同一事务中完成，中间使用重复起始信号。
    i2c_msg messages[2]{};
    messages[0].addr = address_;
    messages[0].len = 1;
    messages[0].buf = &reg;
    messages[1].addr = address_;
    messages[1].flags = I2C_M_RD;
    messages[1].len = length;
    messages[1].buf = data;
    i2c_rdwr_ioctl_data transfer{messages, 2};
    const int result = ioctl(fd_, I2C_RDWR, &transfer);
    if (result < 0)
        return fail_locked(std::string("I²C 读取失败：") + std::strerror(errno));
    if (result != 2)
        return fail_locked("I²C 读取事务未完整执行");
    return true;
}

bool Mpu6050::write_register_locked(std::uint8_t reg, std::uint8_t value)
{
    std::uint8_t bytes[2] = {reg, value};
    i2c_msg message{};
    message.addr = address_;
    message.len = sizeof(bytes);
    message.buf = bytes;
    i2c_rdwr_ioctl_data transfer{&message, 1};
    const int result = ioctl(fd_, I2C_RDWR, &transfer);
    if (result < 0)
        return fail_locked(std::string("I²C 写入失败：") + std::strerror(errno));
    if (result != 1)
        return fail_locked("I²C 写入事务未完整执行");
    return true;
}

bool Mpu6050::initialize()
{
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_ = false;
    calibrated_ = false;
    bias_dps_.fill(0.0f);
    last_error_.clear();
    if (fd_ < 0)
        return fail_locked("请先打开 MPU6050 所在的 I²C 总线");

    std::uint8_t value = 0;
    if (!read_registers_locked(kWhoAmI, &value, 1))
        return false;
    // AD0 只改变通信地址；地址为 0x69 时，身份寄存器仍应返回 0x68。
    if (value != kExpectedId)
        return fail_locked("MPU6050 身份不匹配，读到的十进制 ID 为 " +
                           std::to_string(value));
    if (!write_register_locked(kPowerManagement1, 0x80))
        return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (!read_registers_locked(kPowerManagement1, &value, 1))
        return false;
    if (value & 0x80)
        return fail_locked("MPU6050 复位尚未完成");

    // 关闭睡眠，使用 X 轴陀螺仪锁相环作为时钟，等待器件输出稳定。
    if (!write_register_locked(kPowerManagement1, 0x01) ||
        !write_register_locked(0x6C, 0x00))
        return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    const std::uint8_t settings[][2] = {
        {0x19, 0x00}, // 低通开启时基准为 1 kHz，分频系数为 1
        {0x1A, 0x02}, // 陀螺仪低通 98 Hz
        {0x1B, 0x18}, // 陀螺仪 ±2000 度/秒，灵敏度为 16.4 计数每度/秒
        {0x1C, 0x00}, // 加速度计 ±2 g
        {0x23, 0x00}, // 关闭先进先出缓冲区的数据源
        {0x6A, 0x00}, // 关闭内部辅助 I²C 主机和先进先出缓冲区
        {0x37, 0x00}, // 只通过读取状态寄存器清除中断标志
        {0x38, 0x01}, // 开启数据就绪标志；轮询读取，不需要连接 INT 引脚
        {0x6B, 0x01}, // 正常工作，锁相环时钟
        {0x6C, 0x00}  // 加速度计和陀螺仪三轴全部工作
    };
    for (const auto& setting : settings)
    {
        if (!write_register_locked(setting[0], setting[1]) ||
            !read_registers_locked(setting[0], &value, 1))
            return false;
        if (value != setting[1])
            return fail_locked("MPU6050 配置回读不匹配，寄存器十进制地址为 " +
                               std::to_string(setting[0]));
    }
    if (!read_registers_locked(kInterruptStatus, &value, 1))
        return false;
    initialized_ = true;
    return true;
}

ReadStatus Mpu6050::read_sample_locked(Sample& out)
{
    if (!initialized_)
    {
        fail_locked("MPU6050 尚未完成初始化");
        return ReadStatus::Error;
    }
    // 从状态寄存器连续读取 15 字节：状态、加速度、温度、角速度。
    std::uint8_t bytes[15]{};
    if (!read_registers_locked(kInterruptStatus, bytes, sizeof(bytes)))
        return ReadStatus::Error;
    if (!(bytes[0] & 0x01))
        return ReadStatus::NoData;

    Sample sample;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        sample.accel_raw[axis] = signed_word(bytes[1 + axis * 2], bytes[2 + axis * 2]);
        sample.gyro_raw[axis] = signed_word(bytes[9 + axis * 2], bytes[10 + axis * 2]);
        sample.accel_g[axis] = sample.accel_raw[axis] / kAccelLsbPerG;
        sample.gyro_dps[axis] = sample.gyro_raw[axis] / kGyroLsbPerDps - bias_dps_[axis];
    }
    sample.timestamp_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
    out = sample;
    return ReadStatus::Ok;
}

ReadStatus Mpu6050::read_sample(Sample& out)
{
    std::lock_guard<std::mutex> lock(mutex_);
    last_error_.clear();
    return read_sample_locked(out);
}

bool Mpu6050::calibrate(std::size_t sample_count)
{
    std::lock_guard<std::mutex> lock(mutex_);
    calibrated_ = false;
    bias_dps_.fill(0.0f);
    last_error_.clear();
    if (!initialized_)
        return fail_locked("请先初始化 MPU6050，再进行静止校准");
    if (sample_count < 100 || sample_count > 2000)
        return fail_locked("校准样本数须在 100～2000 之间");

    // 在线计算均值和方差，不缓存全部样本，不在此处启动任何后台线程。
    double mean[3]{};
    double square_sum[3]{};
    std::size_t count = 0;
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    while (count < sample_count)
    {
        if (Clock::now() >= deadline)
            return fail_locked("校准超时，未能取得足够的新样本");
        Sample sample;
        const ReadStatus status = read_sample_locked(sample);
        if (status == ReadStatus::Error)
            return false;
        if (status == ReadStatus::Ok)
        {
            double acceleration_squared = 0.0;
            for (float acceleration : sample.accel_g)
                acceleration_squared += acceleration * acceleration;
            if (acceleration_squared < 0.64 || acceleration_squared > 1.44)
                return fail_locked("校准时加速度明显偏离重力，请保持小车静止");
            ++count;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double delta = sample.gyro_dps[axis] - mean[axis];
                mean[axis] += delta / count;
                square_sum[axis] += delta * (sample.gyro_dps[axis] - mean[axis]);
            }
        }
        if (count < sample_count)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        if (std::sqrt(square_sum[axis] / (count - 1)) > kMaximumCalibrationStddevDps)
            return fail_locked("校准时角速度波动过大，请停止晃动或排查振动");
    }
    for (std::size_t axis = 0; axis < 3; ++axis)
        bias_dps_[axis] = static_cast<float>(mean[axis]);
    calibrated_ = true;
    return true;
}

bool Mpu6050::is_open() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return fd_ >= 0;
}

bool Mpu6050::is_initialized() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return initialized_;
}

bool Mpu6050::is_calibrated() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return calibrated_;
}

std::array<float, 3> Mpu6050::bias_dps() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return bias_dps_;
}

std::string Mpu6050::last_error() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return last_error_;
}

bool Mpu6050::fail_locked(const std::string& message)
{
    last_error_ = message;
    return false;
}

} // 陀螺仪命名空间结束
