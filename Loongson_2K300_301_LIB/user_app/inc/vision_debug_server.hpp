#ifndef USER_APP_VISION_DEBUG_SERVER_HPP
#define USER_APP_VISION_DEBUG_SERVER_HPP

#include "vision.hpp"
#include "board_system_monitor.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace vision
{
// 只提供视觉诊断和参数调试，不包含电机命令。TCP 8091，文本行协议。
class DebugServer
    {
    public:
        explicit DebugServer(std::atomic<bool>& app_running, std::string config_path = "");
        ~DebugServer();
        bool start();
        DebugConfig config() const;
    void publish(const ElementDiagnostic& result, const VisionResult& path,
                 const DebugConfig& applied);

    private:
        void serve();
        bool command(int client, const std::string& line);
        bool send_state(int client);
        bool save_config(const DebugConfig& config);
        std::string config_path_;
        std::atomic<bool>& app_running_;
        std::atomic<bool> stop_{false};
        int listener_ = -1;
        std::thread worker_;
        mutable std::mutex mutex_;
        DebugConfig config_;
        DebugConfig applied_config_;
    ElementDiagnostic latest_;
    VisionResult latest_path_;
        BoardSystemMonitor system_monitor_;
    };
} 
#endif
