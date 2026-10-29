#ifndef USER_APP_HMI_MENU_HPP
#define USER_APP_HMI_MENU_HPP
#include "cruise_profiles.hpp"
#include <string>

namespace hmi
{
enum class Key { None, Up, Down, Ok, Back };
enum class Page { Home, Image, Gears, Speed, Turn };
// 菜单不访问硬件、摄像头或控制器；共用档位事务检查版本和停车状态。
class Menu
{
public:
    explicit Menu(cruise::ProfileAccess access, std::function<void(std::uint64_t)> start)
        : access_(std::move(access)), start_(std::move(start)) {}
    void key(Key key);
    void refresh();
    std::vector<std::string> lines() const;
    Page page() const { return page_; }
private:
    void save();
    cruise::ProfileAccess access_;
    std::function<void(std::uint64_t)> start_;
    cruise::Profiles snapshot_;
    cruise::Profile draft_;
    Page page_ = Page::Home;
    int selected_ = 0, step_ = 0;
    bool editing_ = false, confirming_ = false, loaded_ = false, dirty_ = false;
    std::uint64_t draft_revision_ = 0;
    std::uint64_t confirm_revision_ = 0;
    std::string status_ = "OK SELECT; HOLD BACK";
};
}
#endif
