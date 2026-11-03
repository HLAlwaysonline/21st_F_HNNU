#ifndef USER_APP_VISION_DEBUG_SERVER_HPP
#define USER_APP_VISION_DEBUG_SERVER_HPP

#include "vision.hpp"
#include "cruise_control.hpp"
#include "board_system_monitor.hpp"
#include "vision_ring_debug.hpp"
#include "vision_board_live.hpp"
#include "vision_main_bypass.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace vision
{
// TCP 8091视觉调试；环岛低速启停只转交运行层，复用现有电机门控。
class DebugServer
    {
    public:
        struct CameraStatus
        {
            unsigned sequence = 0;
            int requested = 0, actual_x1000 = 0, state = 0; // 0就绪、1等待、2完成、3失败
        };
        explicit DebugServer(std::atomic<bool>& app_running, std::string config_path = "",
                             std::function<cruise::MotorState()> motor_read = {},
                             cruise::RingDriveCommand ring_drive = {},cruise::RingDriveCommand board_drive = {});
        ~DebugServer();
        bool start();
        DebugConfig config() const;
        CameraStatus camera_status() const;
        void publish_camera(unsigned sequence, int requested, double actual, bool success);
        struct RingRequest {
            bool active=false;
            unsigned revision=0;
            DebugConfig config;
            RingPatchTuning tuning;
        };
        RingRequest ring_request();
        void publish_ring(const RingDebugFrame& frame,unsigned revision);
        VisionResult ring_path(const RingDebugFrame& frame,unsigned revision);
        struct BoardRequest {
            bool active=false;
            unsigned revision=0;
            DebugConfig config;
            BoardLiveTuning tuning;
            bool capture_requested=false;
        };
        BoardRequest board_request();
        VisionResult board_path(const BoardLiveFrame& frame,unsigned revision);
        void publish_board(const BoardLiveFrame& frame,unsigned revision);
        MainBypassConfig main_bypass_config() const;
        void publish_main_bypass(const MainBypassResult& result);
    void publish(const ElementDiagnostic& result, const VisionResult& path,
                 const DebugConfig& applied);

    private:
        void serve();
        bool command(int client, const std::string& line);
        bool main_bypass_command(int client,const std::string& line);
        std::string main_bypass_line() const;
        MainBypassConfig main_bypass_;
        MainBypassResult main_bypass_result_;
        bool send_state(int client);
        bool save_config(const DebugConfig& config);
        bool ring_command(int client,const std::string& line);
        void close_ring();
        std::string ring_config_line() const;
        std::string ring_drive_json() const;
        bool board_command(int client,const std::string& line);
        void close_board();
        std::string board_config_line() const;
        std::string board_drive_json() const;
        cruise::MotionSource capture_motion(const cruise::MotorState& motor) const; // 调用者持mutex_。
        std::string config_path_;
        const std::function<cruise::MotorState()> motor_read_;
        const cruise::RingDriveCommand ring_drive_;
        const cruise::RingDriveCommand board_drive_;
        BoardRequest board_;
        bool board_driving_=false,board_route_used_=false;
        BoardClickSnapshot board_capture_;
        mutable cruise::MotionSource board_capture_motion_=cruise::MotionSource::None;
        std::string board_capture_reply_;
        std::uint64_t board_capture_until_ms_=0;
        const char* board_drive_reason_="stopped";
        std::uint64_t board_until_ms_=0;
        std::string board_result_;
        VisionResult board_control_path_;
        bool ring_driving_=false;
        const char* ring_drive_reason_="stopped";
        CameraStatus camera_;
        std::atomic<bool>& app_running_;
        std::atomic<bool> stop_{false};
        int listener_ = -1;
        std::thread worker_;
        mutable std::mutex mutex_;
        DebugConfig config_;
        DebugConfig applied_config_;
        RingRequest ring_;
        std::uint64_t ring_until_ms_=0;
        std::string ring_result_;
        VisionResult ring_control_path_; // 当前会话/参数版本的逐帧结果，独立于限频画面。
    ElementDiagnostic latest_;
    VisionResult latest_path_;
        BoardSystemMonitor system_monitor_;
    };
} 
#endif
