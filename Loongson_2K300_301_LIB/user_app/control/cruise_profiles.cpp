#include "cruise_profiles.hpp"
#include <cerrno>
#include <fstream>
#include <limits>
#include <sstream>
#include <unistd.h>

namespace cruise
{
namespace { constexpr std::size_t kMaxGears = 64; }
std::string profile_values(const Profile& p)
{
    std::ostringstream out;
    out << settings_values(p.control);
    for (int value : p.extra) out << ' ' << value;
    return out.str();
}
bool profile_valid(const Profile& p)
{
    const int lower[] = {0, 0, 500, 0, 0, 0, 0, -36000, 0, 0, 1, 100, 500};
    const int upper[] = {board::kMotorPwmMax, 1, 1000, 7000, 100000, 100000, 10000, 36000, 15000, 50000, 2000, 72000, 1000};
    for (std::size_t i = 0; i < p.extra.size(); ++i)
        if (p.extra[i] < lower[i] || p.extra[i] > upper[i]) return false;
    return p.control.schedule.enabled && valid_config(p.control) && (p.extra[4] || p.extra[5]);
}
bool parse_profile(std::istream& input, Profile& profile, int version)
{
    Profile candidate = profile;
    std::ostringstream core;
    long long value;
    for (int i = 0; i < (version == 1 ? 12 : 13); ++i)
    {
        if (!(input >> value)) return false;
        core << value << ' ';
    }
    std::istringstream controls(core.str());
    if (!parse_settings(controls, candidate.control, version)) return false;
    for (int& item : candidate.extra)
    {
        if (!(input >> value) || value < -100000 || value > 100000) return false;
        item = static_cast<int>(value);
    }
    std::string extra;
    if ((input >> extra) || !profile_valid(candidate)) return false;
    profile = candidate;
    return true;
}
bool selected_matches(const Profiles& p)
{
    return p.selected && p.selected <= p.gears.size() && p.gears[p.selected - 1].calibrated &&
        profile_values(p.current) == profile_values(p.gears[p.selected - 1].values);
}
const char* change_profiles(Profiles& p, ProfileAction action, std::size_t id,
    std::uint64_t revision, const Profile& values)
{
    if (revision != p.revision) return "changed";
    if (p.revision >= static_cast<std::uint64_t>(std::numeric_limits<long long>::max())) return "revision";
    if (action == ProfileAction::Add)
    {
        if (p.gears.size() >= kMaxGears) return "full";
        Gear gear; gear.values = p.current;
        p.gears.push_back(gear);
    }
    else
    {
        if (action != ProfileAction::Update && (!id || id > p.gears.size())) return "id";
        if (action == ProfileAction::Select)
        {
            if (p.gears[id - 1].calibrated) p.current = p.gears[id - 1].values;
            p.selected = id;
        }
        else
        {
            if (!profile_valid(values)) return "config";
            p.current = values;
            if (action == ProfileAction::Save)
            {
                p.gears[id - 1] = Gear{true, values};
                p.selected = id;
            }
        }
    }
    ++p.revision;
    return nullptr;
}
bool save_profiles(const std::string& path, const Profiles& p)
{
    if (!p.revision || !p.selected || p.selected > p.gears.size() || p.gears.size() > kMaxGears ||
        !profile_valid(p.current)) return false;
    std::ostringstream out;
    out << "CRUISE_GEARS 2 " << p.revision << ' ' << p.selected << ' ' << p.gears.size() << '\n'
        << profile_values(p.current) << '\n';
    for (const auto& gear : p.gears)
    {
        if (!profile_valid(gear.values)) return false;
        out << gear.calibrated << ' ' << profile_values(gear.values) << '\n';
    }
    return save_text(path, out.str());
}
bool load_profiles(const std::string& path, Profiles& p)
{
    // 旧的cruise_params.conf只在档位文件不存在时作为迁移初值。
    if (access(path.c_str(), F_OK)) return errno == ENOENT;
    std::ifstream in(path);
    Profiles candidate;
    std::string tag, line, extra;
    int version; long long revision, selected, count;
    if (!(in >> tag >> version >> revision >> selected >> count) || tag != "CRUISE_GEARS" || (version != 1 && version != 2) ||
        revision < 1 || selected < 1 || selected > count || count < 5 || count > static_cast<long long>(kMaxGears)) return false;
    std::getline(in, line);
    if (line.find_first_not_of(" \r\t") != std::string::npos) return false;
    candidate.revision = static_cast<std::uint64_t>(revision);
    candidate.selected = static_cast<std::size_t>(selected);
    candidate.current = p.current; // 保留当前硬件方向等非调参值。
    if (!std::getline(in, line)) return false;
    std::istringstream current(line);
    if (!parse_profile(current, candidate.current, version)) return false;
    candidate.gears.resize(static_cast<std::size_t>(count));
    for (auto& gear : candidate.gears)
    {
        if (!std::getline(in, line)) return false;
        std::istringstream entry(line);
        int calibrated;
        if (!(entry >> calibrated) || (calibrated != 0 && calibrated != 1)) return false;
        gear.values = p.current;
        if (!parse_profile(entry, gear.values, version)) return false;
        gear.calibrated = calibrated != 0;
    }
    if (in >> extra) return false;
    if (in.bad()) return false;
    p = candidate;
    return true;
}
std::string profiles_reply(const Profiles& p)
{
    std::ostringstream out;
    out << "GEARS 2 " << p.revision << ' ' << p.selected << ' ' << selected_matches(p) << ' ' << p.gears.size();
    for (const auto& gear : p.gears) out << ' ' << gear.calibrated;
    out << "\nGEAR_VALUES 2 " << p.revision << ' ' << profile_values(p.current) << '\n';
    return out.str();
}
}
