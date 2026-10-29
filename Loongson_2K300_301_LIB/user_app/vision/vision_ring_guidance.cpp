#include "vision_ring_guidance.hpp"
#include "vision_lookahead.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace vision
{
RingGuidanceFrame RingGuidance::update(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const cv::Mat& H, const cv::Mat& inverse,
    const DebugConfig& config, std::uint64_t number, std::uint64_t timestamp,
    int top_y, bool allow_entry, const RingPatchTuning& tuning)
{
    RingGuidanceFrame output;
    if (!allow_entry && machine_.status().stage==RingPatchStage::Normal)
    { machine_.reset(); return output; }
    output.ring=machine_.update(binary,start,left,right,timestamp,top_y,tuning);
    if (output.ring.status.side==RingSide::Right)
    { machine_.reset(); output.ring={}; output.ring.reason=RingFrameReason::Ordinary; return output; }
    if (!output.active()) return output;
    auto& guidance=output.guidance;
    guidance.result.frame=number;
    guidance.result.timestamp_ms=timestamp;
    guidance.result.target_y=kLookaheadNearY;
    guidance.reason="RING_UNAVAILABLE";
    if (!valid_debug_config(config,binary.rows)) return output;
    const auto& ring=output.ring;
    const auto stage=ring.status.stage;
    const bool patched=ring.reason==RingFrameReason::Ready;
    if (!patched && ring.reason!=RingFrameReason::Ordinary)
    {
        guidance.reason=ring.reason==RingFrameReason::Blocked?"RING_PATCH_BLOCKED":"RING_MISSING";
        return output;
    }
    GuidancePath first_outer;
    const bool outer_first=stage==RingPatchStage::FirstSeen && ring.features.a_held;
    if(outer_first)
    {
        auto selected=config;selected.lookahead=start.y-kLookaheadNearY;
        first_outer=make_normal_guidance(binary,start,right,false,H,inverse,selected,number,timestamp,top_y);
        if(first_outer.result.valid) {guidance=std::move(first_outer);return output;}
    }
    auto l=left,r=right;
    if (patched)
    {
        if (ring.patch.points.empty() || (ring.patch.boundary!=RingSide::Left &&
            ring.patch.boundary!=RingSide::Right)) return output;
        const auto& original=ring.patch.boundary==RingSide::Left?left:right;
        BorderTrace inferred;inferred.stop_reason=BorderStopReason::ReachedLimit;
        const cv::Point near(cvRound(ring.patch.points.front().x),cvRound(ring.patch.points.front().y));
        if (near.y!=start.y)
        {
            const auto count=observed_border_size(original);
            const auto end=original.points.begin()+count;
            const auto anchor=std::find(original.points.begin(),end,near);
            if (anchor==end)
            {
                if(stage!=RingPatchStage::FirstSeen || !ring.features.a_held)
                { guidance.reason="RING_ANCHOR_MISSING"; return output; }
                // 缓存A已离开当前轮廓，仅使用有限A-P段，不强造起扫点到旧A的连接。
            }
            else inferred.points.assign(original.points.begin(),anchor);
        }
        for (auto p:ring.patch.points) inferred.points.emplace_back(cvRound(p.x),cvRound(p.y));
        if (ring.patch.boundary==RingSide::Left) { l=std::move(inferred); r={}; }
        else { r=std::move(inferred); l={}; }
    }
    else if (ring.follow_boundary==RingSide::Right) l={};
    else if (ring.follow_boundary==RingSide::Left) r={};
    const auto lp=process_border(l,binary.size()),rp=process_border(r,binary.size());
    const bool finite_turn=patched && stage==RingPatchStage::ExitApproach;
    const bool finite_patch=finite_turn || (patched && (stage==RingPatchStage::FirstSeen || stage==RingPatchStage::InitialEntry));
    const auto lc=finite_patch?std::vector<BorderTurn>{}:find_corner_candidates(calculate_border_turns(lp),true);
    const auto rc=finite_patch?std::vector<BorderTurn>{}:find_corner_candidates(calculate_border_turns(rp),false);
    const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
    auto selected=config;
    selected.lookahead=start.y-kLookaheadNearY;
    const auto trace=make_road_trace(l,r,lp,rp,start,binary.cols,selected,top_y);
    guidance=select_guidance_path(binary,start,trace,{},
        {l,lp,lc,lt},{r,rp,rc,rt},H,inverse,selected,number,timestamp,top_y);
    if(stage==RingPatchStage::FirstSeen && !guidance.result.valid)
    {
        // A-P靠近下沿后可能不足以前瞻；复用本帧已核验直线的外侧边界，不重扫或外推。
        auto outer=outer_first?std::move(first_outer):
            make_normal_guidance(binary,start,right,false,H,inverse,selected,number,timestamp,top_y);
        if(outer.result.valid || (outer.center.size()>guidance.center.size())) guidance=std::move(outer);
    }
    if (finite_turn && guidance.center.empty())
    {
        // 急折处完整法线会停止；只核验本帧有限补线自身的法线前缀，不接回旧右上支路。
        BorderTrace segment;segment.stop_reason=BorderStopReason::ReachedLimit;
        for (auto p:ring.patch.points) segment.points.emplace_back(cvRound(p.x),cvRound(p.y));
        guidance=make_normal_guidance(binary,start,segment,false,H,inverse,selected,number,timestamp,top_y);
    }
    if (finite_turn || stage==RingPatchStage::EntryTurn)
    {
        // 默认100mm；独立调试窗口可调，只接受本帧可靠中线足够长的目标。
        const int arc_mm=finite_turn?tuning.exit_arc_mm:tuning.turn_arc_mm;
        const auto target=sample_ring_arc_target(binary,guidance.center,H,static_cast<float>(arc_mm));
        auto& result=guidance.result;
        result=VisionResult{};
        result.frame=number;result.timestamp_ms=timestamp;
        result.target_y=-1;
        result.valid_rows=static_cast<int>(guidance.center.size());
        guidance.reason=target.reason==RingArcReason::TooShort?"RING_ARC_SHORT":"RING_ARC_INVALID";
        if (target.reason==RingArcReason::Ready && guidance.path_source!=PathSource::None)
        {
            result.valid=result.target_found=true;
            result.target_y=cvRound(target.point.y);
            result.center_x2=cvRound(target.point.x*2);
            result.deviation_x2=result.center_x2-binary.cols;
            result.source=guidance.path_source;
            guidance.reason=arc_mm==100?"RING_ARC100":"RING_ARC";
        }
    }
    return output;
}

void draw_ring_guidance(cv::Mat& image, const RingGuidanceFrame& frame)
{
    if (!frame.active() || image.empty() || image.type()!=CV_8UC3) return;
    const auto draw=[&](const std::vector<cv::Point2f>& points,cv::Scalar color) {
        std::vector<cv::Point> pixels;
        for (auto p:points) pixels.emplace_back(cvRound(p.x),cvRound(p.y));
        if (pixels.size()>1) cv::polylines(image,pixels,false,color,1,cv::LINE_8);
    };
    if (frame.ring.reason==RingFrameReason::Ready) draw(frame.ring.patch.points,{0,255,0});
    draw(frame.guidance.center,{0,0,255});
    const auto& target=frame.guidance.result;
    if (target.valid && target.target_found)
        cv::circle(image,{target.center_x2,2*target.target_y},4,{255,100,0},cv::FILLED,cv::LINE_8,1);
}
}
