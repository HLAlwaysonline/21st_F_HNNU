#ifndef USER_APP_VISION_RING_HPP
#define USER_APP_VISION_RING_HPP

#include "vision.hpp"

namespace vision
{
// 下列数字采用理工左环岛的阶段编号；右环岛显示时加1。
enum class RingPhase : std::uint8_t
{
    Normal = 0, Approach = 1, EntryGap = 11, Entering = 21,
    Inside = 31, Exiting = 41, Recovering = 61, Fault = 255
};
enum class RingSide : std::uint8_t { None, Left, Right };
enum class RingFaultReason : std::uint8_t
{
    None, FrameGap, ObservationLost, StageTimeout, CornerConflict
};

struct RingBoundaryEvidence
{
    std::size_t samples = 0; // 可靠前缀滤波/重采样后的像素点数
    int invalid_samples = 0; // 原始跟踪的无效侧方采样次数，不是丢失行数
    std::size_t corners = 0;
    CornerType first_corner = CornerType::Unknown;
    float turn_sum_deg = 0; // 累加绝对值>10度的窗口转角，只作初始诊断门限
};
struct RingObservation
{
    bool start_valid = false;
    RingBoundaryEvidence left, right;
};
struct RingStatus
{
    RingPhase phase = RingPhase::Normal;
    RingSide side = RingSide::None;
    bool observation_valid = false; // 当前阶段证据足够；入口缺口不表示双边都完整
    RingFaultReason fault_reason = RingFaultReason::None;
};

int ring_reference_code(const RingStatus& status);
const char* ring_phase_name(RingPhase phase);
const char* ring_fault_reason_name(RingFaultReason reason);

// 状态机本身不修改轮廓/中线/动力；guidance模块读取阶段进行选线。
// 每个新采集帧调用一次；frame和timestamp_ms都必须严格递增。
// 1/11阶段超时撤销候选；21以后观测丢失/超时仍进入FAULT。
class RingTracker
{
public:
    RingStatus update(const RingObservation& observation,
                      std::uint64_t frame, std::uint64_t timestamp_ms);
private:
    RingStatus status_;
    RingPhase pending_phase_ = RingPhase::Normal;
    RingSide pending_side_ = RingSide::None;
    unsigned pending_frames_ = 0;
    std::uint64_t pending_since_ = 0, stage_since_ = 0;
    std::uint64_t last_frame_ = 0, last_time_ = 0, last_good_time_ = 0;
    bool initialized_ = false;
};
}
#endif
