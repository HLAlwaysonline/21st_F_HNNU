#ifndef USER_APP_BOARD_SYSTEM_MONITOR_HPP
#define USER_APP_BOARD_SYSTEM_MONITOR_HPP

#include <cstdint>
#include <istream>

namespace vision
{
struct SystemUsage
{
    std::uint64_t timestamp_ms = 0;
    int cpu_x100 = -1; // 百分比的 100 倍；-1 表示尚无有效的采样间隔。
    std::int64_t memory_used_kib = -1;
    std::int64_t memory_total_kib = -1;
};

// 由诊断服务线程每秒调用；不读取摄像头或电机设备。
class BoardSystemMonitor
{
public:
    void sample(std::uint64_t timestamp_ms);
    void sample(std::istream& cpu_stat, std::istream& meminfo,
                std::uint64_t timestamp_ms);
    const SystemUsage& latest() const { return latest_; }

private:
    bool have_previous_cpu_ = false;
    std::uint64_t previous_total_ = 0;
    std::uint64_t previous_idle_ = 0;
    SystemUsage latest_;
};
} // namespace vision
#endif
