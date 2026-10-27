#include "mpu6050.hpp"
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace
{
volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }
using Clock = std::chrono::steady_clock;
}

int main(int argc, char** argv)
{
    if (argc > 3 || (argc > 1 && std::string(argv[1]) == "--help"))
    {
        std::cout << "用法：mpu6050_check [I2C设备 默认" << board::kImuI2cDevice << "] [运行秒数 默认30]\n"
                  << "使用0x" << std::hex << unsigned(board::kImuI2cAddress) << std::dec
                  << "地址；启动静止校准，之后以5ms周期读取，不操作电机。\n";
        return argc > 3 ? 2 : 0;
    }
    char* end = nullptr;
    const long seconds = argc > 2 ? std::strtol(argv[2], &end, 10) : 30;
    if (seconds < 1 || seconds > 3600 || (argc > 2 && (end == argv[2] || *end)))
    {
        std::cerr << "运行秒数须为1～3600的整数。\n";
        return 2;
    }
    std::signal(SIGINT, stop); std::signal(SIGTERM, stop);
    gyro::Mpu6050 imu;
    std::cout << "[imu] 请保持车体完全静止，勿与其他IMU程序同时运行，正在校准……\n"
              << std::flush;
    if (!imu.open(argc > 1 ? argv[1] : board::kImuI2cDevice, board::kImuI2cAddress) ||
        !imu.initialize() || !imu.calibrate())
    {
        std::cerr << "[imu] " << imu.last_error() << '\n';
        return 1;
    }
    const auto bias = imu.bias_dps();
    std::printf("[imu] bias_dps X=%.4f Y=%.4f Z=%.4f\n", bias[0], bias[1], bias[2]);
    std::cout << "[imu] 可以手动转动车体；yaw是Z轴积分相对转角，按芯片原轴符号输出。\n"
              << "[imu] 静止、向右转90度、回原位，记录Z和yaw符号；Ctrl+C结束。\n";
    auto next = Clock::now(), last_report = next, last_ok = next;
    const auto deadline = next + std::chrono::seconds(seconds);
    std::uint64_t previous_ns = 0, samples = 0, no_data = 0, window_samples = 0, gaps = 0;
    double yaw = 0, previous_z = 0;
    long long max_read_us = 0, max_dt_us = 0;
    bool angle_valid = true;
    while (running && Clock::now() < deadline)
    {
        const auto read_begin = Clock::now();
        gyro::Sample sample;
        const auto status = imu.read_sample(sample);
        const auto now = Clock::now();
        max_read_us = std::max(max_read_us, static_cast<long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(now - read_begin).count()));
        if (status == gyro::ReadStatus::Error)
        {
            std::cerr << "[imu] 读取失败：" << imu.last_error() << '\n';
            return 1;
        }
        if (status == gyro::ReadStatus::NoData) ++no_data;
        else
        {
            ++samples; ++window_samples; last_ok = now;
            if (previous_ns)
            {
                if (sample.timestamp_ns > previous_ns)
                    max_dt_us = std::max(max_dt_us, static_cast<long long>(
                        (sample.timestamp_ns - previous_ns) / 1000));
                if (sample.timestamp_ns <= previous_ns || sample.timestamp_ns - previous_ns > 50000000)
                {
                    ++gaps; angle_valid = false; // 缺采不能拿旧角速度补足整段转角。
                }
                else
                {
                    const auto dt_ns = sample.timestamp_ns - previous_ns;
                    yaw += (previous_z + sample.gyro_dps[2]) * 0.5 * (dt_ns / 1e9);
                }
            }
            previous_ns = sample.timestamp_ns; previous_z = sample.gyro_dps[2];
            if (now - last_report >= std::chrono::milliseconds(200))
            {
                const double elapsed = std::chrono::duration<double>(now - last_report).count();
                std::printf("[imu] Hz=%.1f dps XYZ=%+.3f,%+.3f,%+.3f "
                    "g XYZ=%+.3f,%+.3f,%+.3f yaw_deg=%+.2f angle_valid=%d "
                    "max_read_us=%lld max_dt_us=%lld no_data=%llu gaps=%llu\n",
                    window_samples / elapsed, sample.gyro_dps[0], sample.gyro_dps[1], sample.gyro_dps[2],
                    sample.accel_g[0], sample.accel_g[1], sample.accel_g[2], yaw, int(angle_valid),
                    max_read_us, max_dt_us, static_cast<unsigned long long>(no_data),
                    static_cast<unsigned long long>(gaps));
                std::fflush(stdout);
                window_samples = 0; last_report = now;
            }
        }
        if (now - last_ok > std::chrono::milliseconds(500))
        {
            std::cerr << "[imu] 连续500ms没有新样本，测试失败。\n";
            return 1;
        }
        next += std::chrono::milliseconds(5);
        if (next < Clock::now()) next = Clock::now() + std::chrono::milliseconds(5);
        std::this_thread::sleep_until(next);
    }
    std::printf("[imu] done samples=%llu yaw_deg=%+.2f angle_valid=%d gaps=%llu\n",
        static_cast<unsigned long long>(samples), yaw, int(angle_valid),
        static_cast<unsigned long long>(gaps));
    return samples && angle_valid ? 0 : 1;
}
