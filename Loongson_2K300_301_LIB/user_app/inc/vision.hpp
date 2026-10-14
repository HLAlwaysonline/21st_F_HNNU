#ifndef USER_APP_VISION_HPP
#define USER_APP_VISION_HPP

#include <vector>
#include <cstdint>
#include <opencv2/core.hpp>

namespace vision
{
    // 道路像素的三种状态。
    constexpr int kRoadBlack = 0;
    constexpr int kRoadWhite = 255;
    constexpr int kRoadInvalid = 125;

    // 安全读取道路像素。
    // valid_mask 为空时，只检查图像类型、坐标和像素值。
    // valid_mask 非空时：0 表示无效区域，非零表示有效区域。
    int road_pixel_at(
            const cv::Mat& binary,
            int x,
            int y,
            const cv::Mat& valid_mask = cv::Mat()
        );
    // 配对边界跟踪的停止原因；保留原0～4编号。
    enum class BorderStopReason : std::uint8_t
        {
            InvalidSeed, // 0：输入或起点不合法
            ReachedTop,  // 1：到达图像顶部
            BelowStart,  // 2：试图进入起始行下方
            TurnLimit,   // 3：净转向累计达到保护上限
            StepLimit,   // 4：迭代次数达到保护上限
            MetOther,    // 5：两侧相遇、相邻或碰到对方路径
            ReachedLimit // 6：到达有效区域上边界
        };
// 独立边界跟踪的结果。
    struct BorderTrace
        {
            std::vector<cv::Point> points;
            int invalid_samples = 0; // 移动时，侧方为无效区域的次数
            BorderStopReason stop_reason = BorderStopReason::InvalidSeed;
        };

    //========查找起始线=========
    struct StartLine
        {
            bool valid = false;
            int y = -1;
            int left_x = -1;
            int right_x = -1;
        };
    // 同时写入两侧轮廓；top_y使用原图行坐标，不裁切或改变图像尺寸。
    void trace_borders(
        const cv::Mat& binary,
        const StartLine& start,
        BorderTrace& left,
        BorderTrace& right,
        int top_y,
        int max_steps = 1200);

    //========在二值图像中查找起始线========= 
    StartLine find_start_line(
        const cv::Mat& binary,
        int bottom_skip,
        int min_width
        );

    // 沿轮廓点序列均值滤波，再按弧长重采样；单位仍是原图像素。
    std::vector<cv::Point2f> process_border(
        const BorderTrace& border, int filter_window = 5, float spacing = 3.0f);

    enum class TraceStopReason : std::uint8_t
        {
            InvalidInput,
            NoStart,
            ReachedTop,
            NoWhiteSegment,
            CenterJumpExceeded
        };
    // 新轮廓的同行输出视图，供当前前瞻/诊断接口使用；不再逐行搜索白段。
    struct RoadTrace
        {
            std::vector<cv::Point> left;
            std::vector<cv::Point> right;
            std::vector<cv::Point> center;
            TraceStopReason stop_reason = TraceStopReason::InvalidInput;
            int stop_y = -1;
        };

    // 扫线质量诊断：统计整条已提取轨迹。
    struct TraceQuality
        {
            bool input_ok = false;

            int left_clipped_rows = 0;   // 原始左轮廓碰到画面左端的行数
            int right_clipped_rows = 0;  // 原始右轮廓碰到画面右端的行数

            int width_jump_rows = 0;     // 宽度变化超过警戒值的行数
            int max_width_step = 0;      // 最大的相邻行宽度变化
            int max_width_step_y = -1;   // 最大变化发生在哪一行
        };
    //========分析轨迹质量=========
    TraceQuality analyze_trace_quality(
        const RoadTrace& trace,
        int image_width,// 图像宽度
        int width_step_limit// 宽度变化警戒值
        );
    // 板端每帧使用的参数；上位机的“板端调试”窗口只读写这一份。
    struct DebugConfig
        {
            int threshold = 135;// 二值化阈值
            bool auto_threshold = true;// 是否自动阈值
            int bottom_skip = 50;// 底部跳过行数
            int min_width = 12;// 起点白段/轮廓同行配对的最小宽度
            int max_shift = 35;// 轮廓同行中点的最大相邻行偏移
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
            bool target_found = false;   // 是否扫描到合法的前瞻行数据
            bool left_visible = false;   // 前瞻行左端点没有碰到画面左端
            bool right_visible = false;  // 前瞻行右端点没有碰到画面右端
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
    // 取每侧轮廓首次向上经过该行的位置；没有双侧数据就停止，不补造丢线。
    RoadTrace make_road_trace(
        const BorderTrace& raw_left, const BorderTrace& raw_right,
        const std::vector<cv::Point2f>& left,
        const std::vector<cv::Point2f>& right,
        const StartLine& start, int image_width, const DebugConfig& config);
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
