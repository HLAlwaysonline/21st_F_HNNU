#ifndef USER_APP_CRUISE_SETTINGS_HPP
#define USER_APP_CRUISE_SETTINGS_HPP

#include "cruise_control.hpp"
#include <iosfwd>
#include <string>

namespace cruise
{
// 协议和文件共用整数单位：速度为毫米/秒，P、视觉比例和偏差阈值为百分之一，转向D为千分之一。
std::string settings_values(const Config& config);
bool parse_settings(std::istream& input, Config& config, int version = 2);
std::string settings_path(); // 可执行程序同目录的cruise_params.conf，与工作目录无关。
bool load_settings(const std::string& path, Config& config); // 不存在保留默认；损坏/读取失败返回false。
bool save_settings(const std::string& path, const Config& config);
// 配置共用的临时文件、同步、原子替换；调用方负责串行写同一个路径。
bool save_text(const std::string& path, const std::string& data);
}
#endif
