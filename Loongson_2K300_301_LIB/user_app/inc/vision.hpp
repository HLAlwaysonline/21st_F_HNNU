#ifndef USER_APP_VISION_HPP
#define USER_APP_VISION_HPP

#include <vector>
#include <cstdint>
#include <opencv2/core.hpp>

namespace vision
{
    //========查找起始线=========
    struct StartLine
        {
            bool valid = false;
            int y = -1;
            int left_x = -1;
            int right_x = -1;
        };
    
    
    
    //========在二值图像中查找起始线========= 
    StartLine find_start_line(
        const cv::Mat& binary,
        int bottom_skip,
        int min_width
        );

    //========在二值图像中查找车道线=========
    enum class TraceStopReason : std::uint8_t
        {
            InvalidInput,
            NoStart,
            ReachedTop,
            NoWhiteSegment,
            CenterJumpExceeded
        };
    //===是一个“轨迹结果”数据结构，用来保存一帧图像中检测到的道路边界和跟踪状态。
    struct RoadTrace
        {
            std::vector<cv::Point> left;
            std::vector<cv::Point> right;
            std::vector<cv::Point> center;

            TraceStopReason stop_reason = TraceStopReason::InvalidInput;
            int stop_y = -1;
        };
    // 板端每帧使用的参数；上位机的“板端调试”窗口只读写这一份。
    struct DebugConfig
        {
            int threshold = 135;// 二值化阈值
            bool auto_threshold = true;// 是否自动阈值
            int bottom_skip = 50;// 底部跳过行数
            int min_width = 12;// 车道线最小宽度
            int max_shift = 35;// 车道线最大偏移
            int lookahead = 65;// 前向搜索距离
            int cross_expand = 30;// 车道线扩展距离
            int ring_expand = 25;// 环岛扩展距离
            int stable_limit = 8;// 稳定元素数量阈值
        };
    // 每帧的诊断结果；上位机的“板端调试”窗口只读。
    struct ElementDiagnostic
        {
            std::uint64_t frame = 0;
            int threshold_used = -1;
            int start_y = -1;
            int start_left = -1;
            int start_right = -1;
            int target_y = -1;
            int target_left = -1;
            int target_right = -1;
            int valid_rows = 0;
            int left_expand = 0;
            int right_expand = 0;
            // 0=无候选, 1=十字, 2=左环岛, 3=右环岛, 4=目标行未找到。
            int candidate = 4;
        };

    // 供后续控制模块读取的单帧路径结果。无效时不使用偏差值。
    struct VisionResult
        {
            std::uint64_t frame = 0;
            std::uint64_t timestamp_ms = 0; // steady_clock 单调时间
            bool valid = false;
            int target_y = -1;//前瞻行数
            int center_x2 = -1;// 中线 x 的两倍，保留半像素
            int deviation_x2 = 0;// 相对图像中心的偏差两倍；正值向右
            int road_width = 0;// 道路宽度
            int valid_rows = 0; // 有效行数
        };
    //========根据轨迹和起始线生成路径结果=========
    VisionResult make_vision_result(
        const RoadTrace& trace,// 轨迹结果
        const StartLine& start,// 起始线
        int lookahead,// 前向搜索距离
        int image_width,// 图像宽度
        std::uint64_t frame,   // 帧编号
        std::uint64_t timestamp_ms);// steady_clock 单调时间
    //========检查调试参数是否在合理范围内=========
    bool valid_debug_config(const DebugConfig& config, int image_height = 240);
    //========根据轨迹和起始线生成元素诊断结果=========
    ElementDiagnostic diagnose_elements(
        const RoadTrace& trace, const StartLine& start,
        const DebugConfig& config);
    //=======寻线函数========
    RoadTrace trace_white_road(
            const cv::Mat& binary,
            const StartLine& start,
            int min_width,
            int max_shift
        );
    //========捕获图像并保存为 vision_gray.png 和 vision_binary.png=========
    bool capture_and_save();
    //========通过 HTTP 流式传输旋转后的灰度图像=========
    bool stream_gray_http(void (*on_frame)() = nullptr);
}

#endif
