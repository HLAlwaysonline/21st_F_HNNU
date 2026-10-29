// TFT1.8 mmap/ioctl、ASCII字体与三按键交互移植自自主开发/user_app/hmi/hmi.cpp。
// 不迁移源工程的相机、控制算法和参数单位；图像复用当前板端二值帧。
#include "hmi.hpp"
#include "board_config.hpp"
#include "lq_display_font.hpp"
#include "lq_reg_gpio.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace hmi
{
namespace
{
std::uint64_t milliseconds()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr std::uint16_t black = 0, white = 0xffff, green = 0x07e0;
}
struct Screen::Device
{
    int fd = -1;
    std::uint16_t* pixels = nullptr;
    std::array<std::unique_ptr<ls_gpio>, 3> keys;
    struct Button { bool raw = false, stable = false, long_sent = false, blocked = true;
        std::uint64_t changed = 0, pressed = 0; };
    std::array<Button, 3> states;
    ~Device() { close_display(); }
    bool open_keys()
    {
        const int pins[] = {board::kButtonUpGpio, board::kButtonDownGpio, board::kButtonOkGpio};
        for (std::size_t i = 0; i < keys.size(); ++i)
            keys[i].reset(new ls_gpio(static_cast<gpio_pin_t>(pins[i]), GPIO_MODE_IN));
        return true;
    }
    void close_display()
    {
        if (pixels) munmap(pixels, board::kDisplayMapBytes);
        pixels = nullptr;
        if (fd >= 0) close(fd);
        fd = -1;
    }
    bool open_display()
    {
        if (pixels) return true;
        fd = ::open(board::kDisplayDevice, O_RDWR | O_CLOEXEC);
        if (fd < 0) return false;
        void* mapped = mmap(nullptr, board::kDisplayMapBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED) { close_display(); return false; }
        pixels = static_cast<std::uint16_t*>(mapped);
        std::uint8_t resolution[2]{};
        if (ioctl(fd, _IO('t', 3)) < 0 || read(fd, resolution, 2) != 2 ||
            resolution[0] != board::kDisplayWidth || resolution[1] != board::kDisplayHeight)
        { close_display(); return false; }
        return true;
    }
    void pixel(int x, int y, std::uint16_t color)
    {
        if (pixels && x >= 0 && y >= 0 && x < board::kDisplayWidth && y < board::kDisplayHeight)
            pixels[y * board::kDisplayWidth + x] = __builtin_bswap16(color);
    }
    bool flush() { return pixels && ioctl(fd, _IO('t', 1)) >= 0; }
    void blank()
    {
        if (!pixels) return;
        std::fill_n(pixels, board::kDisplayWidth * board::kDisplayHeight, black);
        flush();
    }
    void text(int y, const std::string& text, std::uint16_t color = white)
    {
        int x = 0;
        for (unsigned char c : text)
        {
            if (x + 6 > board::kDisplayWidth) break;
            const auto* glyph = Font_code8[(c >= 32 && c <= 126 ? c : '?') - 32];
            for (int column = 0; column < 6; ++column)
                for (int row = 0; row < 8; ++row)
                    pixel(x + column, y + row, glyph[column] & (1U << row) ? color : black);
            x += 6;
        }
    }
    Key poll(std::uint64_t now)
    {
        Key event = Key::None;
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            const auto level = keys[i]->gpio_level_get();
            auto& b = states[i];
            if (level == GPIO_LEVEL_INVALID) { b.blocked = true; continue; }
            const bool pressed = level == GPIO_LOW;
            if (b.blocked) // 开机、行驶恢复或无效读数后，必须先稳定松开，避免误触启动。
            {
                if (pressed) b.changed = now;
                else if (now - b.changed >= board::kButtonDebounceMs) b = Button{false, false, false, false, now, now};
                continue;
            }
            if (pressed != b.raw) { b.raw = pressed; b.changed = now; }
            if (b.raw != b.stable && now - b.changed >= board::kButtonDebounceMs)
            {
                b.stable = b.raw;
                if (b.stable)
                {
                    b.pressed = now; b.long_sent = false;
                    if (i < 2) event = i == 0 ? Key::Up : Key::Down;
                }
                else if (i == 2 && !b.long_sent) event = Key::Ok;
            }
            if (i == 2 && b.stable && !b.long_sent && now - b.pressed >= board::kButtonLongMs)
            { b.long_sent = true; event = Key::Back; }
        }
        return event;
    }
};
Screen::Screen(cruise::ProfileAccess profiles, std::function<cruise::MotorState()> motor,
    std::function<void(std::uint64_t)> start)
    : device_(new Device), menu_(std::move(profiles), std::move(start)), motor_(std::move(motor)) {}
Screen::~Screen() { stop(); }
bool Screen::open()
{
    try { return device_->open_keys(); }
    catch (...) { std::fprintf(stderr, "[HMI] buttons unavailable; PC control remains available.\n"); return false; }
}
void Screen::pause()
{
    paused_.store(true); wants_image_.store(false);
    std::lock_guard<std::mutex> lock(display_mutex_);
    device_->blank(); device_->close_display();
    for (auto& b : device_->states) b.blocked = true;
}
void Screen::offer_frame(const cv::Mat& binary)
{
    if (!wants_image_.load() || paused_.load()) return;
    const auto now = milliseconds();
    if (now < next_frame_ms_) return;
    next_frame_ms_ = now + 200; // 仅视觉线程调用。
    std::lock_guard<std::mutex> lock(frame_mutex_);
    frame_ = binary.clone();
}
void Screen::stop()
{
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    pause();
}
void Screen::run()
{
    thread_ = std::thread([this] {
        try
        {
            std::uint64_t next_display = 0, retry = 0;
            bool reported = false;
            std::vector<std::string> previous;
            while (!stop_.load())
            {
                const auto now = milliseconds();
                if (!paused_.load() && motor_().mode == cruise::MotorMode::Stopped)
                {
                    Key event = Key::None;
                    { std::lock_guard<std::mutex> lock(display_mutex_);
                      if (!paused_.load()) event = device_->poll(now); }
                    menu_.key(event); // 不持屏幕锁访问参数，防止启车/存盘锁顺序反转。
                    menu_.refresh();
                    const auto lines = menu_.lines();
                    const bool image = menu_.page() == Page::Image;
                    wants_image_.store(image);
                    std::lock_guard<std::mutex> lock(display_mutex_);
                    if (!paused_.load() && motor_().mode == cruise::MotorMode::Stopped &&
                        (!device_->pixels || lines != previous || (image && now >= next_display)) && now >= retry)
                    {
                        if (!device_->open_display())
                        {
                            if (!reported) std::fprintf(stderr, "[HMI] TFT1.8 unavailable; retrying while stopped.\n");
                            reported = true; retry = now + 1000;
                        }
                        else
                        {
                            reported = false;
                            std::fill_n(device_->pixels, board::kDisplayWidth * board::kDisplayHeight, black);
                            if (image)
                            {
                                cv::Mat frame;
                                { std::lock_guard<std::mutex> frame_lock(frame_mutex_); frame = frame_; }
                                if (!frame.empty())
                                    for (int y = 16; y < board::kDisplayHeight; ++y)
                                        for (int x = 0; x < board::kDisplayWidth; ++x)
                                        {
                                            // 沿用原工程竖屏预览旋转；不重新运行识别或控制。
                                            const int sx = (y - 16) * frame.cols / (board::kDisplayHeight - 16);
                                            const int sy = frame.rows - 1 - x * frame.rows / board::kDisplayWidth;
                                            device_->pixel(x, y, frame.at<unsigned char>(sy, sx) ? white : black);
                                        }
                                device_->text(0, "BINARY; HOLD OK BACK", green);
                            }
                            else
                                for (std::size_t i = 0; i < lines.size(); ++i)
                                    device_->text(static_cast<int>(i) * 16, lines[i], i == 0 ? green : white);
                            if (!device_->flush()) device_->close_display();
                            previous = lines; next_display = now + 200;
                        }
                    }
                }
                else wants_image_.store(false);
                std::this_thread::sleep_for(std::chrono::milliseconds(board::kButtonPollMs));
            }
        }
        catch (...) { std::fprintf(stderr, "[HMI] screen stopped; PC control remains available.\n"); }
    });
}
}
