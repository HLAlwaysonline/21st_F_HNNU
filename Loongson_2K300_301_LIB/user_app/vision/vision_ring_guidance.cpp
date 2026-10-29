#include "vision_ring_guidance.hpp"
#include "vision_lookahead.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace vision
{
BorderTrace trace_ring_outer(const cv::Mat& binary, cv::Point entry_v,
    RingSide side, int top_y, int bottom_y, int max_steps)
{
    BorderTrace trace;
    if(binary.empty() || binary.type()!=CV_8UC1 || !supported_image_size(binary.size()) ||
        (side!=RingSide::Left && side!=RingSide::Right) || top_y<0 || bottom_y>=binary.rows ||
        top_y>bottom_y || max_steps<=0 || entry_v.x<0 || entry_v.x>=binary.cols ||
        entry_v.y<top_y || entry_v.y>bottom_y) return trace;
    const auto actual=[&](cv::Point p) {
        return cv::Point(side==RingSide::Left?p.x:binary.cols-1-p.x,p.y);
    };
    const auto pixel=[&](cv::Point p) {
        if(p.x<0 || p.x>=binary.cols || p.y<top_y || p.y>bottom_y) return kRoadInvalid;
        const auto q=actual(p);
        return vehicle_occluded(q.x,q.y,binary.size())?kRoadInvalid:road_pixel_at(binary,q.x,q.y);
    };
    // 与右边界相同的黑在右侧走法，但从V的内侧黑邻点起步，避免沿旧右边线向右。
    const cv::Point step[8]={{0,-1},{1,-1},{1,0},{1,1},
        {0,1},{-1,1},{-1,0},{-1,-1}};
    cv::Point p=actual(entry_v);
    int back=6;
    if(pixel(p)!=kRoadWhite || pixel(p+step[back])!=kRoadBlack) return trace;
    max_steps=std::min(max_steps,8*binary.cols);
    trace.points.reserve(static_cast<std::size_t>(std::min(max_steps,2*binary.cols))+1);
    trace.points.push_back(entry_v);
    cv::Point cycle_point;
    int cycle_back=-1;
    for(int count=0;count<max_steps;++count)
    {
        if(p.x==0 || p.x==binary.cols-1 || p.y==top_y || p.y==bottom_y)
        { trace.stop_reason=BorderStopReason::ReachedLimit; return trace; }
        int previous=back;
        bool moved=false;
        for(int i=1;i<=8;++i)
        {
            const int neighbour=(back-i+16)%8;
            const auto next=p+step[neighbour];
            const int value=pixel(next);
            if(value==kRoadInvalid)
            {
                ++trace.invalid_samples;
                trace.invalid_side_indices.push_back(trace.points.size()-1);
                trace.stop_reason=BorderStopReason::ReachedLimit;
                return trace;
            }
            if(value!=kRoadWhite) { previous=neighbour; continue; }
            const auto back_step=p+step[previous]-next;
            int next_back=0;
            while(next_back<8 && step[next_back]!=back_step) ++next_back;
            if(next_back==8) break;
            if(next==cycle_point && next_back==cycle_back)
            { trace.stop_reason=BorderStopReason::TurnLimit; return trace; }
            if(cycle_back<0) { cycle_point=next;cycle_back=next_back; }
            trace.points.push_back(actual(next));
            p=next;back=next_back;moved=true;
            break;
        }
        if(!moved) { trace.stop_reason=BorderStopReason::TurnLimit; return trace; }
    }
    trace.stop_reason=BorderStopReason::StepLimit;
    return trace;
}

RingGuidanceFrame RingGuidance::update(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const cv::Mat& H, const cv::Mat& inverse,
    const DebugConfig& config, std::uint64_t number, std::uint64_t timestamp,
    int top_y, bool allow_entry, const RingPatchTuning& tuning)
{
    RingGuidanceFrame output;
    if (!allow_entry && machine_.status().stage==RingPatchStage::Normal)
    { machine_.reset(); return output; }
    output.ring=machine_.update(binary,start,left,right,timestamp,top_y,tuning);
    if (!output.active()) return output;
    auto& guidance=output.guidance;
    guidance.result.frame=number;
    guidance.result.timestamp_ms=timestamp;
    guidance.result.target_y=kLookaheadNearY;
    guidance.reason="RING_UNAVAILABLE";
    if(output.ring.status.side==RingSide::Right)
    { guidance.reason="RING_RIGHT_CLASSIFIED"; return output; }
    if (!valid_debug_config(config,binary.rows)) return output;
    auto& ring=output.ring;
    const auto stage=ring.status.stage;
    if(stage==RingPatchStage::Discover)
    { guidance.reason="RING_DISCOVERING"; return output; }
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
        if (stage==RingPatchStage::InitialEntry)
        {
            ring.outer_trace=trace_ring_outer(binary,ring.features.entry_v,
                ring.status.side,top_y,start.y);
            if(observed_border_size(ring.outer_trace)<2)
            { guidance.reason="RING_OUTER_MISSING"; return output; }
        }
        else if ((stage==RingPatchStage::FirstSeen ||
            (stage==RingPatchStage::Leaving && !ring.features.p_held && near==ring.features.p)) &&
            near.y!=start.y)
        {
            const auto count=observed_border_size(original);
            const auto end=original.points.begin()+count;
            const auto anchor=std::find(original.points.begin(),end,near);
            if (anchor==end)
            {
                if(stage==RingPatchStage::FirstSeen && !ring.features.a_held)
                { guidance.reason="RING_ANCHOR_MISSING"; return output; }
                // A或P不在本帧轮廓上时只使用有限段，不强造起扫点到旧坐标的连接。
            }
            else inferred.points.assign(original.points.begin(),anchor);
        }
        for (auto p:ring.patch.points) inferred.points.emplace_back(cvRound(p.x),cvRound(p.y));
        if(stage==RingPatchStage::InitialEntry)
        {
            const auto count=observed_border_size(ring.outer_trace);
            for(std::size_t i=0;i<count;++i)
                if(inferred.points.empty() || inferred.points.back()!=ring.outer_trace.points[i])
                    inferred.points.push_back(ring.outer_trace.points[i]);
        }
        if (ring.patch.boundary==RingSide::Left) { l=std::move(inferred); r={}; }
        else { r=std::move(inferred); l={}; }
    }
    else if (ring.follow_boundary==RingSide::Right) l={};
    else if (ring.follow_boundary==RingSide::Left) r={};
    const auto lp=process_border(l,binary.size()),rp=process_border(r,binary.size());
    const auto lc=patched?std::vector<BorderTurn>{}:find_corner_candidates(calculate_border_turns(lp),true);
    const auto rc=patched?std::vector<BorderTurn>{}:find_corner_candidates(calculate_border_turns(rp),false);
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
    if (patched && stage!=RingPatchStage::FirstSeen && guidance.center.empty())
    {
        // 有限补线的法线仍须通过本帧白区、连续连接、遮挡和55行检查。
        guidance=make_normal_guidance(binary,start,
            ring.patch.boundary==RingSide::Left?l:r,
            ring.patch.boundary==RingSide::Left,H,inverse,selected,number,timestamp,top_y);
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
    if(frame.ring.outer_trace.points.size()>1)
        cv::polylines(image,frame.ring.outer_trace.points,false,{255,255,0},1,cv::LINE_8);
    draw(frame.guidance.center,{0,0,255});
    const auto& target=frame.guidance.result;
    if (target.valid && target.target_found)
        cv::circle(image,{target.center_x2,2*target.target_y},4,{255,100,0},cv::FILLED,cv::LINE_8,1);
}
}
