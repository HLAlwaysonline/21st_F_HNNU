#ifndef USER_APP_VISION_RING_PATCH_HPP
#define USER_APP_VISION_RING_PATCH_HPP
#include "vision_ring.hpp"
#include <array>
namespace vision {
// 用户六阶段，0为普通道路；按本次环岛锁定点位身份。
enum class RingPatchStage : std::uint8_t {
    Normal=0,Discover=1,FirstSeen=2,InitialEntry=3,Inside=4,InnerExit=5,Leaving=6
};
struct RingPatchStatus {RingPatchStage stage=RingPatchStage::Normal;RingSide side=RingSide::None;};
struct RingPatchTuning {
    std::array<int,7> confirm_ms{{80,80,80,80,80,80,80}};
    int a_drop=6,p_prominence=2,island_width=6,outer_tolerance=4;
    int a_near_y=65; // 原图行号；发现阶段先沿外侧直边接近，到此行才确认P。
    int p_exit_margin=18; // RING v2兼容字段；阶段2→3改由当前A缺失与V出现确认。
    int p_track_step=18;
    int entry_move=6,entry_track_step=12;
    int inner_v_prominence=3,inner_move=4,inner_track_step=12;
    int outer_move=4,outer_track_step=12;
    int exit_p_track_step=18; // RING v2旧参数占位；阶段6不再查P，不参与计算。
};
struct RingPatchFeatures {
    cv::Point a{-1,-1},p{-1,-1};
    bool a_held=false,p_held=false; // 阶段2本帧缺A时保留最后A；p_held保留v2字段，始终false。
    cv::Point entry_v{-1,-1},inner_v{-1,-1},outer_v{-1,-1};
};
enum class RingPatchReason : std::uint8_t {NoPatch,Ready,MissingFeature,BadInput};
struct RingPatch {
    RingPatchReason reason=RingPatchReason::BadInput;
    RingSide boundary=RingSide::None;
    std::vector<cv::Point2f> points; // 近→远有限段，保留中点半像素精度。
};
enum class RingFrameReason : std::uint8_t {Ordinary,Ready,MissingFeature,Blocked,Ambiguous,BadInput,UntrustedBorder};
struct RingPatchFrame {
    RingPatchStatus status;
    RingPatchFeatures features;
    RingPatch patch; // 虚拟补边可跨黑；中线另验白区/遮挡，不代表控制valid。
    BorderTrace outer_trace; // 阶段3从当前V向左扫的本帧实测外环。
    RingFrameReason reason=RingFrameReason::BadInput;
    cv::Point blocked{-1,-1};
    bool transitioned=false;
    bool discovery_by_runs=false; // 仅游程证据的阶段1，尚未确认A/P。
    bool v_departing=false; // 本帧V缺失，且已具备位移与ROI边缘离场证据；非普通漏检。
    RingSide follow_boundary=RingSide::None;
};
class RingPatchMachine {
public:
    bool start(RingSide side);
    bool advance(RingPatchStage next); // 只允许1→2→3→4→5→6→0。
    RingPatchStatus status() const {return status_;}
    RingPatchFrame update(const cv::Mat& binary,const StartLine& start,
        const BorderTrace& left,const BorderTrace& right,std::uint64_t timestamp_ms,int top_y,
        const RingPatchTuning& tuning={});
    void reset();
private:
    RingPatchStatus status_;
    bool timed_=false,confirming_=false,v_moved_=false;
    bool discovery_by_runs_=false;
    std::uint64_t discovery_lost_ms_=0;
    std::uint64_t last_ms_=0,confirm_ms_=0;
    RingSide confirming_side_=RingSide::None;
    cv::Point first_a_{-1,-1},first_p_{-1,-1};
    cv::Point last_v_{-1,-1},initial_v_{-1,-1};
};
// 2:A-P；3:动态中点M-入环V；5:内V-(0,58)；6:本帧左起扫点-出环V。不改图像。
RingPatch make_ring_patch(const RingPatchStatus& status,const RingPatchFeatures& features,
    const StartLine& start,cv::Size image_size,int top_y);
enum class RingAPReason : std::uint8_t {BadInput,NoA,NoP,OuterMissing,OuterCurved,PatchBlocked,Ready,NoV,Approach};
struct RingAPResult {
    RingAPReason reason=RingAPReason::BadInput;
    RingPatchFeatures features;
    RingPatch patch;
};
RingAPResult locate_ring_ap(const cv::Mat& binary,const StartLine& start,
    const BorderTrace& left,const BorderTrace& right,RingSide side,int top_y,const RingPatchTuning& tuning={});
// 无时序的几何候选；后半内/外V身份由先出现/离场/重现序列确认。
RingPatchFeatures locate_ring_landmarks(const cv::Mat& binary,const StartLine& start,
    const BorderTrace& left,const BorderTrace& right,RingSide side,int top_y);
// 阶段3/6共用入口形状V检查；历史V只限制搜索窗，缺点不输出旧V。
RingAPResult locate_ring_entry(const cv::Mat& binary,const StartLine& start,
    const BorderTrace& left,const BorderTrace& right,const RingPatchStatus& status,int top_y,
    const RingPatchTuning& tuning={},cv::Point previous_v={-1,-1});
const char* ring_ap_reason_name(RingAPReason reason);
}
#endif
