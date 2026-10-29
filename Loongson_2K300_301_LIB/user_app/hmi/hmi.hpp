#ifndef USER_APP_HMI_HPP
#define USER_APP_HMI_HPP
#include "hmi_menu.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <opencv2/core.hpp>

namespace hmi
{
class Screen
{
public:
    Screen(cruise::ProfileAccess profiles, std::function<cruise::MotorState()> motor,
        std::function<void(std::uint64_t)> start);
    ~Screen();
    // 在其余SDK资源创建完成后、运行线程启动前注册按键，避免SDK注册表并发写。
    bool open();
    void run();
    void stop();
    void pause(); // 启用电机前同步黑屏；不持有控制器锁调用。
    void release() { paused_.store(false); }
    void offer_frame(const cv::Mat& binary); // 只复制IMAGE页面需要的最新帧，最多5Hz。
private:
    struct Device;
    std::unique_ptr<Device> device_;
    Menu menu_;
    std::function<cruise::MotorState()> motor_;
    std::atomic<bool> stop_{false}, paused_{false}, wants_image_{false};
    std::thread thread_;
    std::mutex display_mutex_, frame_mutex_;
    cv::Mat frame_;
    std::uint64_t next_frame_ms_ = 0;
};
}
#endif
