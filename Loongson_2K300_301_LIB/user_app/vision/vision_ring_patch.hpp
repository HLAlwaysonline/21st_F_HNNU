#ifndef USER_APP_VISION_RING_PATCH_HPP
#define USER_APP_VISION_RING_PATCH_HPP

#include "vision_ring.hpp"
#include <array>

namespace vision
{
// 《圆环.pdf》第一节的0～7，与旧RingPhase的理工诊断编号不是同一套状态。
enum class RingPatchStage : std::uint8_t
{
    Normal = 0, FirstSeen = 1, InitialEntry = 2, FirstExit = 3,
    EntryTurn = 4, Inside = 5, ExitApproach = 6, Leaving = 7
};
struct RingPatchStatus
{
    RingPatchStage stage = RingPatchStage::Normal;
    RingSide side = RingSide::None;
};

struct RingPatchFrame;
// 独立调试入口使用；阶段1按P接近有效下沿或上方V露出交接。像素阈值以160宽图为基准。
struct RingPatchTuning
{
    std::array<int,8> confirm_ms{{80,80,80,80,80,80,80,80}};
    int a_drop=6, p_prominence=2, island_width=6, outer_tolerance=4;
    int p_exit_margin=18, p_track_step=18;
    int entry_move=6, first_exit_move=2;
    int turn_move=6, turn_near=26, turn_recover=16, turn_inner=20, turn_frame=8;
    int inside_move=4, exit_near=12, exit_recover=12, outlet_support=6;
    int leave_clear_ms=500, leave_reach=27;
    int turn_arc_mm=100, exit_arc_mm=100;
};
// start/advance保留手动事件检查；update用于原始二值帧的离线自动阶段试判。
// 不接控制输出；新录像必须reset，不允许把上一段录像的阶段带入下一段。
class RingPatchMachine
{
public:
    bool start(RingSide side);
    bool advance(RingPatchStage next); // 只允许1→2→…→7→0；活动期间不能换侧。
    RingPatchStatus status() const { return status_; }
    // timestamp_ms是单调递增的采集时间；阈值仅为离线初版，阶段输出不表示控制可用。
    RingPatchFrame update(const cv::Mat& binary, const StartLine& start,
        const BorderTrace& left, const BorderTrace& right, std::uint64_t timestamp_ms, int top_y,
        const RingPatchTuning& tuning = {});
    void reset();
private:
    RingPatchStatus status_;
    bool timed_=false, confirming_=false, saw_inner_=false, inner_progress_=false, saw_outer_near_=false;
    bool outer_progress_=false, exit_progress_=false;
    std::uint64_t last_ms_=0, confirm_ms_=0, inner_ms_=0, outer_ms_=0;
    RingSide confirming_side_=RingSide::None;
    cv::Point entry_start_v_{-1,-1};
    int entry_outer_y_=-1;
    cv::Point first_a_{-1,-1}, first_p_{-1,-1}; // P仅用于定位下一帧搜索窗，x按内侧向外统一。
    cv::Point entry_v_{-1,-1}; // 仅用于阶段2本帧V的搜索和离场证据，不作缺点输出。
    bool first_a_held_=false;
};

struct RingPatchFeatures
{
    // 原图像素坐标；除显式a_held外均来自本帧。inner/outer按已锁定环岛侧解释。
    cv::Point a{-1, -1}, p{-1, -1};
    bool a_held=false; // 仅阶段1：A不可见时沿用本次环岛最后可靠坐标；P始终来自本帧。
    cv::Point inner_v{-1, -1}, outer_v{-1, -1};
    cv::Point inner_break{-1, -1}, outer_break{-1, -1};
    cv::Point exit_anchor{-1, -1}; // 阶段6：内侧画框上本帧白色出口的上缘，不是固定ROI角点。
};
// 仅核对本帧点位：P必须来自ROI内封闭黑岛；内侧V为与内侧画框相连黑支路的下尖端，
// 外侧V为实测外边界向赛道内折返的凹点。未确认的断裂点保持(-1,-1)。
// 不生成补线、不推进状态、不提供控制有效性；右环按锁定侧镜像解释。
RingPatchFeatures locate_ring_landmarks(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, RingSide side, int top_y);
enum class RingPatchReason : std::uint8_t { NoPatch, Ready, MissingFeature, BadInput };
struct RingPatch
{
    RingPatchReason reason = RingPatchReason::BadInput;
    RingSide boundary = RingSide::None; // 被替换的边界侧，不是中线侧。
    std::vector<cv::Point2f> points; // 近→远，阶段1同一行时保留水平A-P；推断段不是实测边界。
};
enum class RingFrameReason : std::uint8_t { Ordinary, Ready, MissingFeature, Blocked, Ambiguous, BadInput, UntrustedBorder };
struct RingPatchFrame
{
    RingPatchStatus status;
    RingPatchFeatures features; // 含本帧断裂候选；尚不是人工阶段真值。
    RingPatch patch; // 仅Ready提供点列；阶段1/2是虚拟边界，可跨黑区，必须另验中线。
    RingFrameReason reason=RingFrameReason::BadInput;
    cv::Point blocked{-1,-1}; // 阶段4允许另验实测路径时，仍保留补线的失败位置。
    bool transitioned=false;
    RingSide follow_boundary=RingSide::None; // 出环选侧策略；不代表边界/中线有效。
};

// 给定状态和特征点，生成补线候选；缺点即拒绝，不缓存旧点、不修改二值图或实测轮廓。
// 当前ROI：start.y=92、top_y=25；状态2取外侧起点与外下角的精确中点→当前上方内V。
// 状态3仍取外侧实测起点→内V，出环取外侧实测起点→外V/断裂。
// 阶段6的外V/断裂尚在时，连接本帧内侧白色出口上缘；无点才沿用普通扫线。
// Ready只表示线段几何成立，不表示中线可用，更不授权动力输出。
RingPatch make_ring_patch(const RingPatchStatus& status, const RingPatchFeatures& features,
    const StartLine& start, cv::Size image_size, int top_y);

enum class RingAPReason : std::uint8_t
{
    BadInput, NoA, NoP, OuterMissing, OuterCurved, PatchBlocked, Ready, NoV
};
struct RingAPResult
{
    RingAPReason reason = RingAPReason::BadInput;
    RingPatchFeatures features;
    RingPatch patch; // 仅Ready时提供点列；拒绝时仍可显示已找到的A/P/V诊断点。
};
// 状态1的单帧定位；复用本帧八邻域轮廓，不改变状态机、不缓存旧特征、不输出控制valid。
RingAPResult locate_ring_ap(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, RingSide side, int top_y,
    const RingPatchTuning& tuning = {});
// 状态2：仅接受InitialEntry及锁定侧；不要求A/P，中点→当前上方内V并补外侧。
// 首次定位核验外侧轮廓，确认后在最后实测V附近查当前尖端及其黑色连接；不输出旧V。
// 虚拟补线可跨黑，中线另验当前白区。定位本身不自动切状态、不授权控制输出。
RingAPResult locate_ring_entry(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const RingPatchStatus& status, int top_y,
    const RingPatchTuning& tuning = {}, cv::Point previous_v={-1,-1});
const char* ring_ap_reason_name(RingAPReason reason);
}
#endif
