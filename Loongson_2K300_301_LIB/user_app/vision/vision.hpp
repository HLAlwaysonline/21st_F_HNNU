#ifndef USER_APP_VISION_HPP
#define USER_APP_VISION_HPP

#include "board_config.hpp"
#include <functional>

#include <vector>
#include <cstdint>
#include <cstddef>
#include <opencv2/core.hpp>

namespace cruise { struct MotorState; }

namespace vision
{
    constexpr int kCameraWidth = board::kCameraWidth, kCameraHeight = board::kCameraHeight;
    constexpr int kCameraFps = board::kCameraFps, kStreamFps = board::kStreamFps;
    // 320×240只作为既有参数/回归的参考坐标，不把小图放大后计算。
    inline int image_y(int reference_y, int height) { return reference_y * height / 240; }
    inline float image_scale(int width) { return width / 320.0f; }
    inline bool supported_image_size(cv::Size size)
    { return size == cv::Size(160,120) || size == cv::Size(320,240); }
    class StreamCadence
    {
    public:
        bool due(std::uint64_t now_ns)
        {
            if (now_ns < next_ns_) return false;
            constexpr std::uint64_t period_ns = 1000000000ULL / kStreamFps;
            // 固定节拍，迟到时跳过错过的时隙，不逐帧累积等待误差或突发补发。
            next_ns_ = now_ns + period_ns - (now_ns - next_ns_) % period_ns;
            return true;
        }
    private:
        std::uint64_t next_ns_ = 0;
    };
    // 道路像素的三种状态。
    constexpr int kRoadBlack = 0;
    constexpr int kRoadWhite = 255;
    constexpr int kRoadInvalid = 125;
    constexpr int kScanTopY = 50; // 320参考行号；160原生为25，起扫92。
    constexpr int kLookaheadY = 130; // 320参考行号；160原生为65，只采样不截断中线。
    constexpr int kVehicleTopY = 180;
    // 固定相机的车头遮挡：只表示不可观测，绝不把它改成白色道路。
    inline bool vehicle_occluded(int x, int y, cv::Size size = cv::Size(320,240))
    { return supported_image_size(size) &&
        x * 320 >= 139 * size.width && x * 320 <= 181 * size.width &&
        y * 240 >= kVehicleTopY * size.height && y < size.height; }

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
            TurnLimit,   // 3：同一轮廓有向状态重复，防止闭环死循环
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
            // 发生上述采样的源点下标，按行走顺序递增；不改变原始轮廓。
            std::vector<std::size_t> invalid_side_indices;
            int frame_edge_samples = 0; // 上述无效采样中，仅左右画外的次数；辅助，不是实测边界。
        };

    // 首次无效侧方采样之前的连续点数；后面的回绕段不再视为可靠观测。
    // 不按转角或Y方向截断，正常回头弯可以保留。
    std::size_t observed_border_size(const BorderTrace& border);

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

    // 在指定起扫行选择最宽连续白段；同宽优先靠近图像中心，不跨黑区拼接。
    StartLine find_start_line(
        const cv::Mat& binary,
        int bottom_skip,
        int min_width
        );

    //========只对无效侧方采样之前的连续轮廓滤波、重采样=========
    std::vector<cv::Point2f> process_border(
        const BorderTrace& border, int filter_window = 5, float spacing = 3.0f);
    inline std::vector<cv::Point2f> process_border(const BorderTrace& border, cv::Size size)
    { return process_border(border, size.width == 160 ? 3 : 5, 3.0f * image_scale(size.width)); }
        // 一个局部转角及其对应的轮廓点位置。
        struct BorderTurn
        {
            std::size_t point_index = 0;
            float angle_deg = 0.0f;
        };

        // points 必须是滤波、重采样后的轮廓，按近处到远处排列。
        std::vector<BorderTurn> calculate_border_turns(
            const std::vector<cv::Point2f>& points,
            int gap = 4);
        // 左边界筛选负转角，右边界筛选正转角。
        // suppress_radius 的单位是重采样轮廓点，不是图像行。
        std::vector<BorderTurn> find_corner_candidates(
            const std::vector<BorderTurn>& turns,
            bool left_side,
            float threshold_deg = 80.0f,
            int suppress_radius = 10);

            enum class CornerType : std::uint8_t
            {
                Invalid, // X：窗口或点列异常
                Unknown, // ?：不能确定上下类型
                Lower,   // D：下拐点
                Upper    // U：上拐点
            };

            // gap 必须与 calculate_border_turns() 一致。
            // 参考方向0度表示图像向上，正值向右旋转。
            CornerType classify_corner(
                const std::vector<cv::Point2f>& points,
                const BorderTurn& corner,
                int gap = 4,
                float forward_heading_deg = 0.0f);

                // 对所有候选分类，返回结果与 corners 一一对应。
            std::vector<CornerType> classify_corners(
                const std::vector<cv::Point2f>& points,
                const std::vector<BorderTurn>& corners,
                int gap = 4,
                float forward_heading_deg = 0.0f);

    // 按原轮廓顺序取首次向上经过该行的交点；index由调用者从0开始逐行复用。
    bool sample_border_row(const std::vector<cv::Point2f>& points,
                           std::size_t& index, int y, float& x);



    // 四点顺序：远左、远右、近右、近左。
    // 输出为图像像素坐标到地面毫米坐标的映射。
    cv::Mat make_ground_homography(
        const std::vector<cv::Point2f>& image_corners,
        float width_mm,
        float length_mm,
        cv::Size image_size = cv::Size(320, 240));

    // 原图边界像素 → 地面毫米坐标，保留输入顺序。
    // valid_roi使用原图坐标，底行必须位于预期的近地面侧。
    // 遇首个无效侧方采样或投影无效点就停止，不跳过后拼接。
    std::vector<cv::Point2f> project_border_to_ground(
        const BorderTrace& border,
        const cv::Mat& H,
        const cv::Rect& valid_roi,
        cv::Size image_size = cv::Size(320, 240));

    // 地面毫米点列：先等距化再滤波/重采样；与像素process_border分开。
    // 保留近→远顺序和终点，不以Y方向截断；至多512点，异常输入返回空。
    std::vector<cv::Point2f> process_ground_border(
        const std::vector<cv::Point2f>& points_mm,
        float spacing_mm = 20.0f, int filter_window = 5);

    // 已等距处理的边界沿内法线偏移半个实测路宽，再等距重采样。
    // 局部退化处停止，少于3点返回空；不沿原切向倒走。
    // 输出仍在棋盘地面坐标系，不是车体偏差；双侧候选须另行核验/选择。
    std::vector<cv::Point2f> make_ground_centerline(
        const std::vector<cv::Point2f>& border_mm,
        float road_width_mm, bool left_side,
        float spacing_mm = 20.0f, int tangent_gap = 2);

    // 地面候选→原图，仅供可视化/后续核验；ground_to_image为H的逆矩阵。
    // 仅裁掉近端位于底边下方的前缀；其余投影异常/出画面即停止，不拼接中间缺段。
    std::vector<cv::Point2f> ground_path_to_image(
        const std::vector<cv::Point2f>& points_mm,
        const cv::Mat& ground_to_image,
        cv::Size image_size = cv::Size(320, 240));
    // 新轮廓的同行输出视图，供当前前瞻/诊断接口使用；不再逐行搜索白段。
    struct RoadTrace
        {
            std::vector<cv::Point> left;
            std::vector<cv::Point> right;
            std::vector<cv::Point> center;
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
            int bottom_skip = 55;// 320参考参数；正式小图用camera_debug_config。
            int min_width = 12;// 起点白段/轮廓同行配对的最小宽度
            int max_shift = 35;// 轮廓同行中点的最大相邻行偏移
            int lookahead = 54;// 参考行距；正式小图行距27、固定目标65。
            int cross_expand = 30;// 车道线扩展距离
            int ring_expand = 25;// 环岛扩展距离
            int stable_limit = 8;// 稳定元素数量阈值
        };
    // 正式160×120参数；DebugConfig默认值保留给320×240参考回放。
    DebugConfig camera_debug_config();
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

    enum class PathSource : std::uint8_t { None, ObservedPair, CrossStraight, LeftNormal, RightNormal, EdgeMeeting, TrendPrediction };
    // 供后续控制模块读取的单帧路径结果。无效时不使用偏差值。
    struct VisionResult
        {
            std::uint64_t frame = 0;
            std::uint64_t timestamp_ms = 0; // steady_clock 单调时间
            bool valid = false;
            bool target_found = false;   // 选中路径是否覆盖合法前瞻，预测须同时检查source。
            bool left_visible = false;   // 实测前瞻左边界未碰边；十字推断边界不标可见
            bool right_visible = false;  // 实测前瞻右边界未碰边；十字推断边界不标可见
            int target_y = -1;//前瞻行数
            int center_x2 = -1;// 中线 x 的两倍，保留半像素
            int deviation_x2 = 0;// 相对图像中心的偏差两倍；正值向右
            int road_width = 0;// 实测像素路宽；单边法线推断时为0（未测得）
            int valid_rows = 0; // 有效行数
            PathSource source = PathSource::None; // 内部来源标记，不单独在线协议传输。
        };
    inline double control_deviation_px(const VisionResult& result)
    { return result.deviation_x2 * (160.0 / kCameraWidth); } // 保留原320像素标尺的转向增益。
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
        const StartLine& start, int image_width, const DebugConfig& config, int top_y = 0);
    //========捕获图像并保存为 vision_gray.png 和 vision_binary.png=========
    bool capture_and_save();
    //========HTTP 原始灰度图 / 板端二值扫线图；只读速度快照用于诊断=========
    // 路径回调在每帧识别后调用，包括无效结果；接收方只复制数据，不能阻塞控制线程。
    bool stream_gray_http(void (*on_frame)() = nullptr,
        const std::function<void(const VisionResult&)>& on_result = {},
        const std::function<cruise::MotorState()>& motor_read = {});
}

#endif
