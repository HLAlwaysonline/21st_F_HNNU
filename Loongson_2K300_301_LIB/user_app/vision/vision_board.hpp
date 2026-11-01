#ifndef USER_APP_VISION_BOARD_HPP
#define USER_APP_VISION_BOARD_HPP

#include "vision.hpp"
#include <limits>

namespace vision {
// 这里识别的是底座几何候选，不是武器/物资/交通工具的语义分类。
struct BoardBase {
    cv::Rect box;
    cv::RotatedRect rectangle;
    float black_fraction=0;
};
std::vector<BoardBase> find_board_bases(const cv::Mat& binary,
    const StartLine& start,int top_y);

struct BoardTrack {
    BoardBase current; // observed=false时为空，不用历史框冒充本帧测量。
    cv::Rect last_box; // 只供定位历史/调试，不供路径生成。
    std::uint64_t id=0;
    bool observed=false,confirmed=false; // confirmed仅表示几何候选连续稳定，不表示语义分类正确。
    const char* reason="NO_BASE";
};
class BoardBaseTracker {
public:
    BoardTrack update(const cv::Mat& binary,const StartLine& start,
        std::uint64_t frame,std::uint64_t timestamp_ms,int top_y);
    void reset() { *this=BoardBaseTracker{}; }
private:
    BoardTrack track_;
    cv::Size size_;
    std::uint64_t frame_=0,time_=0,first_seen_=0,last_seen_=0,next_id_=1;
    unsigned hits_=0;
    bool timed_=false;
};

enum class BoardDirection : std::uint8_t {Unknown,Left,Right,Straight};
enum class BoardPhase : std::uint8_t {Search,Confirm,Approach,Avoid,Pass,Recover,Cooldown,Fault};
enum class BoardAction : std::uint8_t {Observe,Approach,KeepLeft,KeepRight,ReturnToLane,Normal,Stop};
// 物理距离必须在本车标定；0表示未标定，不偷偷填入理工的像素/速度计数。
struct BoardBypassTuning {
    double avoid_m=0,pass_m=0,cooldown_m=0;
    int near_y=65,depart_y=84; // 160×120原图行号；320输入等比例换算。
    std::uint64_t recover_ms=160,timeout_ms=4000;
};
struct BoardMotion {
    bool enabled=false;
    BoardDirection direction=BoardDirection::Unknown; // 当前板的人工/模型指令，不能用底座猜类别。
    double forward_m=std::numeric_limits<double>::quiet_NaN(); // 本次启用后的累计前进里程。
    bool side_path_valid=false; // 对应方向的当帧路线已验证车身净空；像素白不等于车身可通过。
    bool normal_path_valid=false; // 本帧真实循迹恢复；预测路线不能填true。
};
struct BoardBypassStatus {
    BoardPhase phase=BoardPhase::Search;
    BoardDirection direction=BoardDirection::Unknown;
    BoardAction action=BoardAction::Observe;
    std::uint64_t track_id=0;
    const char* reason="OBSERVE_ONLY";
};
// 输出绕行意图，不直接写电机/PID。调用方须提供真实里程及净空核验。
// 默认只观察；Fault保持Stop，必须停机后reset，不因漏检自行恢复。
class BoardBypassMachine {
public:
    BoardBypassStatus update(const BoardTrack& track,const BoardMotion& motion,
        cv::Size size,std::uint64_t timestamp_ms,const BoardBypassTuning& tuning={});
    void reset() { *this=BoardBypassMachine{}; }
private:
    BoardBypassStatus status_;
    bool timed_=false,recovering_=false;
    std::uint64_t time_=0,phase_ms_=0,recover_ms_=0;
    double last_m_=0,phase_m_=0;
};
const char* board_phase_name(BoardPhase phase);
void draw_board_track(cv::Mat& image,const BoardTrack& track,int top_y);
}
#endif
