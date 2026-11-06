#ifndef USER_APP_CRUISE_PROFILES_HPP
#define USER_APP_CRUISE_PROFILES_HPP
#include "cruise_settings.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace cruise
{
// 不包含视觉、连接地址或运行状态。附加值单位与现有测试协议相同。
struct Profile
{
    Config control;
    // 手动PWM，巡航负压选项/占空比，轮速测试目标/P/I/D，角度测试目标/P/D/外环P/限速。
    std::array<int, 13> extra{{600, 0, 600, 0, 2000, 4000, 0, 0, 300, 0, 100, 2000, 600}};
    // 最后一项为独立电调测试占空比；保存它不保存“开启测试”状态。
};
struct Gear { bool calibrated = false; Profile values; };
struct Profiles
{
    std::uint64_t revision = 1;
    std::size_t selected = 1; // 从1开始；选中已标定档时加载参数，启动不要求已存档。
    Profile current;
    std::vector<Gear> gears = std::vector<Gear>(5);
};
enum class ProfileAction { Update, Save, Select, Add };
struct ProfileAccess
{
    std::function<Profiles()> read;
    std::function<const char*(ProfileAction, std::size_t, std::uint64_t, const Profile&)> write;
};
std::string profile_values(const Profile& profile);
bool parse_profile(std::istream& input, Profile& profile, int version = 2);
bool profile_valid(const Profile& profile);
bool selected_matches(const Profiles& profiles);
// 纯状态变更；由运行模块持有互斥锁，检查停车并提交到现有控制器。
const char* change_profiles(Profiles& candidate, ProfileAction action, std::size_t id,
    std::uint64_t expected_revision, const Profile& values);
bool load_profiles(const std::string& path, Profiles& profiles);
bool save_profiles(const std::string& path, const Profiles& profiles);
std::string profiles_reply(const Profiles& profiles);
}
#endif
