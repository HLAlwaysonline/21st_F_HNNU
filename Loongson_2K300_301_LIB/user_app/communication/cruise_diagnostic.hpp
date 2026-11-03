#ifndef USER_APP_CRUISE_DIAGNOSTIC_HPP
#define USER_APP_CRUISE_DIAGNOSTIC_HPP
#include "cruise_control.hpp"
#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
namespace cruise_diag {
// status沿用cruise::Status，8仅表示设备读取异常；read_mask: IMU新样本1、左编码器2、右4、闭环8。
struct Sample {
    std::uint64_t seq=0,ns=0,imu_ns=0,vision_ns=0,frame=0;
    std::uint32_t left_period=0,right_period=0;
    int status=0,read_mask=0,imu_result=-1,mode_before=0,gyro_raw=0;
    bool vision_valid=false,period_ok=false;
    double left_sdk=0,right_sdk=0,left_mps=0,right_mps=0,z_dps=0,deviation=0;
    long long period_us=0,read_us=0,encoder_us=0,step_us=0;
    cruise::Output output;
    cruise::MotorState motor;
    std::array<char,128> error{};
};
struct Snapshot {
    Sample latest;
    std::array<Sample,9> before{},fault{}; // 每类首个未发送故障锁存，发送完成后可记录下一次。
};
class Recorder {
public:
    void publish(const Sample& sample);
    Snapshot snapshot();
    void acknowledge(unsigned kind,std::uint64_t seq);
private:
    std::mutex mutex_;
    Snapshot data_;
};
std::string encode(char kind,const Sample& sample,std::uint64_t tx_ns);
// 只写串口，不接收命令。串口格式化与等待均在观察线程，不能阻塞5ms控制线程。
class Serial {
public:
    explicit Serial(Recorder& recorder):recorder_(recorder) {}
    ~Serial();
    bool start(const char* device);
private:
    void run();
    Recorder& recorder_;
    std::atomic<bool> stop_{false};
    std::thread worker_;
    int fd_=-1;
};
}
#endif
