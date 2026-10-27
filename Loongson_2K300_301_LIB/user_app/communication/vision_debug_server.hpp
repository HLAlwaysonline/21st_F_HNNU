#ifndef USER_APP_VISION_DEBUG_SERVER_HPP
#define USER_APP_VISION_DEBUG_SERVER_HPP

#include "vision.hpp"
#include "cruise_control.hpp"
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
        struct CameraStatus
        {
            unsigned sequence = 0;
            int requested = 0, actual_x1000 = 0, state = 0; // 0就绪、1等待、2完成、3失败
        };
        explicit DebugServer(std::atomic<bool>& app_running, std::string config_path = "",
                             std::function<cruise::MotorState()> motor_read = {});
        ~DebugServer();
        bool start();
        DebugConfig config() const;
        CameraStatus camera_status() const;
        void publish_camera(unsigned sequence, int requested, double actual, bool success);
    void publish(const ElementDiagnostic& result, const VisionResult& path,
                 const DebugConfig& applied);

    private:
        void serve();
        bool command(int client, const std::string& line);
        bool send_state(int client);
        bool save_config(const DebugConfig& config);
        std::string config_path_;
        const std::function<cruise::MotorState()> motor_read_;
        CameraStatus camera_;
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
