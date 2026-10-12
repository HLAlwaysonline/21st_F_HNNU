#include "board_system_monitor.hpp"

#include <cassert>
#include <iostream>
#include <sstream>

int main()
{
    vision::BoardSystemMonitor monitor;
    const std::string memory = "MemTotal: 1024 kB\nMemFree: 10 kB\nMemAvailable: 256 kB\n";
    auto sample = [&](const std::string& cpu, const std::string& mem, std::uint64_t timestamp) {
        std::istringstream cpu_input(cpu), memory_input(mem);
        monitor.sample(cpu_input, memory_input, timestamp);
        return monitor.latest();
    };
    auto result = sample("cpu 100 0 100 800 0 0 0 0 999999 999999\n", memory, 1000);
    assert(result.cpu_x100 == -1 && result.timestamp_ms == 1000);
    assert(result.memory_total_kib == 1024 && result.memory_used_kib == 768);
    result = sample("cpu 150 0 150 850 50 0 0 0 1999999 1999999\n", memory, 2000);
    assert(result.cpu_x100 == 5000); // 200 ticks: 100 busy, 50 idle, 50 iowait.
    result = sample("cpu 150 0 150 1050 50 0 0 0\n", memory, 3000);
    assert(result.cpu_x100 == 0);
    result = sample("cpu 250 0 250 1050 50 0 0 0\n", memory, 4000);
    assert(result.cpu_x100 == 10000);
    result = sample("cpu 250 0 250 1050 50 0 0 0\n", "MemTotal: 1024 kB\n", 5000);
    assert(result.cpu_x100 == -1 && result.memory_used_kib == -1);
    result = sample("cpu 1 0 1 8\n", memory, 6000); // Counter reset.
    assert(result.cpu_x100 == -1);
    result = sample("cpu 2 0 2 16\n", memory, 7000);
    assert(result.cpu_x100 == 2000);
    result = sample("cpu -1 0 0 0\n", "MemTotal: 100 kB\nMemAvailable: 200 kB\n", 8000);
    assert(result.cpu_x100 == -1 && result.memory_total_kib == -1);
    result = sample("cpu 18446744073709551615 1 0 0\n", "", 9000);
    assert(result.cpu_x100 == -1 && result.memory_used_kib == -1);
    result = sample("cpu 1junk 0 1 8\n", memory, 10000);
    assert(result.cpu_x100 == -1);
    result = sample("cpu 2 0 2 16\n", memory, 11000);
    assert(result.cpu_x100 == -1); // Invalid sample cannot serve as a baseline.
    std::cout << "PASS: CPU deltas, idle/iowait, guest exclusion, memory available, reset, invalid inputs\n";
}
