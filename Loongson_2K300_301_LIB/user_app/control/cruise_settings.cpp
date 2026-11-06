#include "cruise_settings.hpp"
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <sstream>
#include <unistd.h>

namespace cruise
{
std::string settings_values(const Config& c)
{
    std::ostringstream out;
    out << std::lround(c.target_mps * 1000) << ' ' << std::lround(c.max_turn_mps * 1000) << ' '
        << std::lround(c.turn.kp * 100) << ' ' << c.left_limit << ' ' << c.right_limit << ' '
        << std::lround(c.turn.kd * 1000) << ' ' << std::lround(c.speed.kp) << ' '
        << std::lround(c.speed.ki) << ' ' << std::lround(c.speed.kd) << ' '
        << std::lround(c.schedule.kp_high * 100) << ' ' << std::lround(c.schedule.low_px * 100) << ' '
        << std::lround(c.schedule.high_px * 100) << ' ' << std::lround(c.vision_gain * 100);
    return out.str();
}
bool parse_settings(std::istream& input, Config& config, int version)
{
    if (version != 1 && version != 2) return false;
    std::array<long long, 13> v{};
    v[12] = 200; // V1没有视觉比例字段，迁移时使用原固定值2.0。
    for (int i = 0; i < (version == 1 ? 12 : 13); ++i)
        if (!(input >> v[i]) || v[i] < 0 || v[i] > 100000) return false;
    std::string extra;
    if (input >> extra) return false;
    Config candidate = config;
    candidate.target_mps = v[0] / 1000.0; candidate.max_turn_mps = v[1] / 1000.0;
    candidate.turn = {v[2] / 100.0, 0, v[5] / 1000.0};
    candidate.left_limit = static_cast<int>(v[3]); candidate.right_limit = static_cast<int>(v[4]);
    candidate.speed = {double(v[6]), double(v[7]), double(v[8])};
    candidate.schedule = {true, v[9] / 100.0, v[10] / 100.0, v[11] / 100.0};
    candidate.vision_gain = v[12] / 100.0;
    if (!valid_config(candidate)) return false;
    config = candidate;
    return true;
}
std::string settings_path()
{
    char executable[4096];
    const auto size = readlink("/proc/self/exe", executable, sizeof(executable));
    if (size <= 0 || size >= static_cast<ssize_t>(sizeof(executable))) return {};
    const std::string path(executable, static_cast<std::size_t>(size));
    return path.substr(0, path.find_last_of('/')) + "/cruise_params.conf";
}
bool load_settings(const std::string& path, Config& config)
{
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT;
    char bytes[1024];
    std::string data;
    ssize_t count;
    while ((count = read(fd, bytes, sizeof(bytes))) > 0)
    {
        data.append(bytes, static_cast<std::size_t>(count));
        if (data.size() > sizeof(bytes)) break;
    }
    const int closed = close(fd);
    if (count < 0 || closed || data.size() > sizeof(bytes)) return false;
    std::istringstream input(data);
    std::string tag; int version = 0;
    return bool(input >> tag >> version) && tag == "CRUISE_TUNING" && parse_settings(input, config, version);
}
bool save_settings(const std::string& path, const Config& config)
{
    if (path.empty() || !config.schedule.enabled || !valid_config(config)) return false;
    return save_text(path, "CRUISE_TUNING 2 " + settings_values(config) + "\n");
}
bool save_text(const std::string& path, const std::string& data)
{
    if (path.empty()) return false;
    const auto temp = path + ".tmp";
    const int fd = open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    std::size_t offset = 0;
    while (offset < data.size())
    {
        const auto count = write(fd, data.data() + offset, data.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        offset += static_cast<std::size_t>(count);
    }
    const bool flushed = offset == data.size() && fsync(fd) == 0;
    const int closed = close(fd);
    if (!flushed || closed || rename(temp.c_str(), path.c_str()))
    { unlink(temp.c_str()); return false; }
    const auto slash = path.find_last_of('/');
    const auto parent = slash == std::string::npos ? "." : slash == 0 ? "/" : path.substr(0, slash);
    const int directory = open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0) return false;
    const bool durable = fsync(directory) == 0;
    close(directory);
    return durable;
}
}
