#ifndef USER_APP_VISION_BOARD_DEBUG_HPP
#define USER_APP_VISION_BOARD_DEBUG_HPP
#include "vision_board.hpp"

namespace vision {
// 独立手推录像实验，不产生控制用VisionResult，不调用有里程保护的BoardBypassMachine。
enum class BoardDebugPhase {Search,Approach,TurnOut,Alongside,Return,Complete,Uncertain};
struct BoardDebugTuning {
    int near_y=65,side_pixels=20,side_y=84;
    int lost_ms=220,recover_ms=600;
};
struct BoardDebugFrame {
    BoardDebugPhase phase=BoardDebugPhase::Search;
    BoardTrack base;
    std::uint64_t target_id=0; // 锁定身份，与本帧检测ID分开；不伪造本帧底座框。
    cv::Rect clipped; // 本帧近端裁切关联候选；不是完整底座确认框。
    bool edge_evidence=false,road_centered=false;
    int near_center=-1,far_center=-1;
    const char* reason="SEARCH_BASE";
};
class BoardDebugProcessor {
public:
    BoardDebugFrame update(const cv::Mat& binary,std::uint64_t frame,std::uint64_t ms,
        BoardDirection direction=BoardDirection::Left,const BoardDebugTuning& tuning={});
    void reset() { *this=BoardDebugProcessor{}; }
private:
    BoardBaseTracker tracker_;
    BoardDebugFrame out_;
    BoardDirection direction_=BoardDirection::Unknown;
    cv::Rect last_box_;
    std::uint64_t id_=0,time_=0,last_seen_=0,partial_ms_=0,recover_since_=0;
    unsigned edge_hits_=0;
    bool timed_=false,recovering_=false;
};
const char* board_debug_phase_name(BoardDebugPhase phase);
void draw_board_debug(cv::Mat& image,const BoardDebugFrame& frame,const BoardDebugTuning& tuning);
}
#endif
