#include "board_system_monitor.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

namespace vision
{
namespace
{
bool read_cpu(std::istream& input, std::uint64_t& total, std::uint64_t& idle)
{
    std::string line, label;
    if (!std::getline(input, line)) return false;
    std::istringstream fields(line);
    if (!(fields >> label) || label != "cpu") return false;
    std::uint64_t ticks[8]{};
    int count = 0;
    std::string token;
    while (count < 8 && fields >> token)
    {
        std::istringstream value(token);
        if (token.front() == '-' || !(value >> ticks[count]) || !value.eof())
            return false;
        if (ticks[count] > std::numeric_limits<std::uint64_t>::max() - total)
            return false;
        total += ticks[count++];
    }
    if (count < 4) return false;
    idle = ticks[3] + ticks[4]; // idle + iowait；guest 已包含在 user/nice 中，不重复计数。
    return true;
}

void read_memory(std::istream& input, SystemUsage& result)
{
    std::int64_t total = -1, available = -1;
    std::string line;
    while (std::getline(input, line))
    {
        std::istringstream fields(line);
        std::string name, unit;
        fields >> name;
        if (name != "MemTotal:" && name != "MemAvailable:") continue;
        std::int64_t value = -1;
        if (!(fields >> value >> unit) || value < 0 || unit != "kB") return;
        if (name == "MemTotal:") total = value;
        else available = value;
    }
    if (total > 0 && available >= 0 && available <= total)
    {
        result.memory_total_kib = total;
        result.memory_used_kib = total - available;
    }
}
}

void BoardSystemMonitor::sample(std::uint64_t timestamp_ms)
{
    std::ifstream cpu("/proc/stat"), memory("/proc/meminfo");
    sample(cpu, memory, timestamp_ms);
}

void BoardSystemMonitor::sample(std::istream& cpu_stat, std::istream& meminfo,
                                std::uint64_t timestamp_ms)
{
    SystemUsage result;
    result.timestamp_ms = timestamp_ms;
    std::uint64_t total = 0, idle = 0;
    const bool valid_cpu = read_cpu(cpu_stat, total, idle);
    if (valid_cpu && have_previous_cpu_ && total > previous_total_ && idle >= previous_idle_)
    {
        const auto delta_total = total - previous_total_;
        const auto delta_idle = idle - previous_idle_;
        if (delta_idle <= delta_total)
            result.cpu_x100 = static_cast<int>(std::lround(
                (delta_total - delta_idle) * 10000.0L / delta_total));
    }
    have_previous_cpu_ = valid_cpu;
    previous_total_ = total;
    previous_idle_ = idle;
    read_memory(meminfo, result);
    latest_ = result;
}
} // namespace vision
