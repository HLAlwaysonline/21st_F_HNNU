#include "gyro.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace gyro
{
namespace
{
constexpr std::uint8_t kWhoAmI = 0x0F;
constexpr std::uint8_t kExpectedWhoAmI = 0x6B;
constexpr std::uint8_t kCtrl1Xl = 0x10;
constexpr std::uint8_t kCtrl2G = 0x11;
constexpr std::uint8_t kCtrl3C = 0x12;
constexpr std::uint8_t kStatusReg = 0x1E;
constexpr std::uint8_t kOutXLG = 0x22;
constexpr std::uint8_t kNewGyroAndAccelData = 0x03;
constexpr std::uint8_t kBlockDataUpdateAndAutoIncrement = 0x44;
constexpr std::uint8_t kAccel833Hz2G = 0x70;
constexpr std::uint8_t kGyro833Hz2000Dps = 0x7C;
constexpr std::uint32_t kMaxRegisterRead = 64;
constexpr float kGyroDpsPerLsb = 0.070f; // ±2000 度/秒量程下，每个原始计数对应的角速度
constexpr float kAccelGPerLsb = 0.000061f; // ±2 g 量程下，每个原始计数对应的加速度

std::int16_t signed_word(const std::uint8_t low, const std::uint8_t high)
    {
        const std::uint16_t bits = static_cast<std::uint16_t>(low) |
        (static_cast<std::uint16_t>(high) << 8);
        return static_cast<std::int16_t>(bits);
    }
} // 匿名命名空间结束

Lsm6dsr::Lsm6dsr()
    : fd_(-1), speed_hz_(0), initialized_(false)
{
}

Lsm6dsr::~Lsm6dsr()
{
    close();
}

bool Lsm6dsr::open(const std::string& device_path, std::uint32_t speed_hz)
{
    std::lock_guard<std::mutex> lock(mutex_);
    close_locked();
    last_error_.clear();

    if (device_path.empty() || speed_hz == 0)
        return fail_locked("SPI device path and speed must be set");

    fd_ = ::open(device_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0)
        return fail_locked("open " + device_path + ": " + std::strerror(errno));

    speed_hz_ = speed_hz;
    if (!configure_spidev_locked(speed_hz))
    {
        close_locked();
        return false;
    }
    return true;
}

void Lsm6dsr::close()
{
    std::lock_guard<std::mutex> lock(mutex_);
    close_locked();
}

void Lsm6dsr::close_locked()
{
    if (fd_ >= 0)
    {
        ::close(fd_);
        fd_ = -1;
    }
    speed_hz_ = 0;
    initialized_ = false;
}

bool Lsm6dsr::configure_spidev_locked(std::uint32_t speed_hz)
{
    std::uint8_t mode = SPI_MODE_0;
    std::uint8_t bits_per_word = 8;

    if (ioctl(fd_, SPI_IOC_WR_MODE, &mode) < 0 ||
        ioctl(fd_, SPI_IOC_WR_BITS_PER_WORD, &bits_per_word) < 0 ||
        ioctl(fd_, SPI_IOC_WR_MAX_SPEED_HZ, &speed_hz) < 0)
        return fail_locked(std::string("configure spidev: ") + std::strerror(errno));

    return true;
}

bool Lsm6dsr::transfer_locked(const std::uint8_t* tx, std::uint8_t* rx,
                              std::uint32_t length)
{
    if (fd_ < 0)
        return fail_locked("SPI device is not open");
    if (tx == nullptr || length == 0)
        return fail_locked("invalid SPI transfer buffer");

    spi_ioc_transfer transfer{};
    transfer.tx_buf = reinterpret_cast<std::uintptr_t>(tx);
    transfer.rx_buf = reinterpret_cast<std::uintptr_t>(rx);
    transfer.len = length;
    transfer.speed_hz = speed_hz_;
    transfer.bits_per_word = 8;

    const int result = ioctl(fd_, SPI_IOC_MESSAGE(1), &transfer);
    if (result < 0)
        return fail_locked(std::string("SPI transfer: ") + std::strerror(errno));
    if (static_cast<std::uint32_t>(result) != length)
        return fail_locked("SPI transfer returned a short byte count");
    return true;
}

bool Lsm6dsr::read_register_locked(std::uint8_t reg, std::uint8_t& value)
{
    std::uint8_t tx[2] = {static_cast<std::uint8_t>(reg | 0x80), 0};
    std::uint8_t rx[2] = {0, 0};
    if (!transfer_locked(tx, rx, sizeof(tx)))
        return false;
    value = rx[1];
    return true;
}

bool Lsm6dsr::read_registers_locked(std::uint8_t first_reg,
                                    std::uint8_t* values,
                                    std::uint32_t length)
{
    if (values == nullptr || length == 0 || length > kMaxRegisterRead)
        return fail_locked("invalid register read length");

    std::array<std::uint8_t, kMaxRegisterRead + 1> tx{};
    std::array<std::uint8_t, kMaxRegisterRead + 1> rx{};
    tx[0] = static_cast<std::uint8_t>(first_reg | 0x80);
    if (!transfer_locked(tx.data(), rx.data(), length + 1))
        return false;

    std::memcpy(values, rx.data() + 1, length);
    return true;
}

bool Lsm6dsr::write_register_locked(std::uint8_t reg, std::uint8_t value)
{
    const std::uint8_t tx[2] = {static_cast<std::uint8_t>(reg & 0x7F), value};
    return transfer_locked(tx, nullptr, sizeof(tx));
}

bool Lsm6dsr::initialize()
{
    std::lock_guard<std::mutex> lock(mutex_);
    initialized_ = false;
    last_error_.clear();

    if (fd_ < 0)
        return fail_locked("SPI device is not open");

    std::uint8_t id = 0;
    if (!read_register_locked(kWhoAmI, id))
        return false;
    if (id != kExpectedWhoAmI)
        return fail_locked("unexpected LSM6DSR WHO_AM_I: " + std::to_string(id));

    // 保留 CTRL3_C 的已有设置，同时启用数据更新锁定 BDU（第 6 位）和
    // 寄存器地址自动递增（第 2 位），用于连续读取 12 字节样本。
    std::uint8_t ctrl3 = 0;
    if (!read_register_locked(kCtrl3C, ctrl3) ||
        !write_register_locked(kCtrl3C,
            static_cast<std::uint8_t>(ctrl3 | kBlockDataUpdateAndAutoIncrement)) ||
        !write_register_locked(kCtrl1Xl, kAccel833Hz2G) ||
        !write_register_locked(kCtrl2G, kGyro833Hz2000Dps))
        return false;

    std::uint8_t check = 0;
    if (!read_register_locked(kCtrl3C, check) ||
        (check & kBlockDataUpdateAndAutoIncrement) !=
            kBlockDataUpdateAndAutoIncrement)
        return fail_locked("LSM6DSR CTRL3_C readback mismatch");
    if (!read_register_locked(kCtrl1Xl, check) || check != kAccel833Hz2G)
        return fail_locked("LSM6DSR CTRL1_XL readback mismatch");
    if (!read_register_locked(kCtrl2G, check) || check != kGyro833Hz2000Dps)
        return fail_locked("LSM6DSR CTRL2_G readback mismatch");

    initialized_ = true;
    last_error_.clear();
    return true;
}

bool Lsm6dsr::read_sample(Sample& out)
{
    std::lock_guard<std::mutex> lock(mutex_);
    last_error_.clear();
    if (!initialized_)
        return fail_locked("LSM6DSR is not initialized");

    std::uint8_t status = 0;
    if (!read_register_locked(kStatusReg, status))
        return false;
    if ((status & kNewGyroAndAccelData) != kNewGyroAndAccelData)
        return fail_locked("no new gyro and accelerometer sample");

    // LSM6DSR 从 0x22 开始的寄存器顺序为：陀螺仪 XYZ，然后是加速度计 XYZ。
    std::uint8_t bytes[12] = {};
    if (!read_registers_locked(kOutXLG, bytes, sizeof(bytes)))
        return false;

    Sample sample;
    for (int axis = 0; axis < 3; ++axis)
    {
        sample.gyro_raw[axis] = signed_word(bytes[axis * 2], bytes[axis * 2 + 1]);
        sample.accel_raw[axis] = signed_word(bytes[6 + axis * 2], bytes[7 + axis * 2]);
        sample.gyro_dps[axis] = sample.gyro_raw[axis] * kGyroDpsPerLsb;
        sample.accel_g[axis] = sample.accel_raw[axis] * kAccelGPerLsb;
    }
    sample.timestamp_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    out = sample;
    return true;
}

bool Lsm6dsr::is_open() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return fd_ >= 0;
}

bool Lsm6dsr::is_initialized() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return initialized_;
}

std::string Lsm6dsr::last_error() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return last_error_;
}

bool Lsm6dsr::fail_locked(const std::string& message)
{
    last_error_ = message;
    return false;
}

} // 陀螺仪命名空间结束
