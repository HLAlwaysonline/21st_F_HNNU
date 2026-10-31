#include "vision_ring_guidance.hpp"
#include "vision_lookahead.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>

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

namespace {
constexpr int kRingTargetMaxY=80;

std::vector<cv::Point2f> normal_center(const BorderTrace& border,bool left_side,
    const cv::Mat& H,cv::Size size,int top,int bottom)
{
    return make_ground_centerline(process_ground_border(project_border_to_ground(
        border,H,{0,top,size.width,bottom-top+1},size)),445.0f,left_side);
}

// 对齐理工的近端中点锚定：截去角点以前的边界后，仍从本帧起扫白段中点出发。
// 连线只作候选；随后逐像素核验，不能跨黑岛或Unknown到达远端。
std::vector<cv::Point2f> anchor_center(const std::vector<cv::Point2f>& center,
    const StartLine& start,const cv::Mat& H,const cv::Mat& inverse,cv::Size size)
{
    if(center.size()<2 || inverse.type()!=CV_64FC1 || inverse.size()!=cv::Size(3,3) ||
        !cv::checkRange(inverse)) return {};
    // 紧弯法线的近端可同时落在画面下、侧外；只去掉有效ROI下方的前缀。
    // 一旦到达ROI高度仍在侧外，就交给公共投影函数拒绝，不跳过中间缺段。
    std::size_t begin=0;
    const auto row=inverse.ptr<double>(2);
    const double reference=row[0]*center.front().x+row[1]*center.front().y+row[2];
    const double scale=std::abs(row[0]*center.front().x)+std::abs(row[1]*center.front().y)+std::abs(row[2]);
    if(!std::isfinite(reference) || scale==0 || std::abs(reference)<=1e-9*scale) return {};
    for(;begin<center.size();++begin) {
        const auto p=center[begin];
        const double w=row[0]*p.x+row[1]*p.y+row[2];
        if(!std::isfinite(w) || w/reference<=1e-9) return {};
        const double y=(inverse.at<double>(1,0)*p.x+inverse.at<double>(1,1)*p.y+inverse.at<double>(1,2))/w;
        if(!std::isfinite(y)) return {};
        if(y<=start.y) break;
    }
    const auto pixels=ground_path_to_image(std::vector<cv::Point2f>(center.begin()+begin,center.end()),inverse,size);
    if(pixels.size()<2) return {};
    std::vector<cv::Point2f> route{{(start.left_x+start.right_x)*.5f,float(start.y)}};
    route.insert(route.end(),pixels.begin(),pixels.end());
    // H在normal_center中已通过地面半平面验证；锚点和远端仍须同在近地面侧。
    const double ground_reference=H.at<double>(2,0)*route.front().x+H.at<double>(2,1)*route.front().y+H.at<double>(2,2);
    if(!std::isfinite(ground_reference) || std::abs(ground_reference)<1e-9) return {};
    for(auto p:route) {
        const double w=H.at<double>(2,0)*p.x+H.at<double>(2,1)*p.y+H.at<double>(2,2);
        if(!std::isfinite(w) || w/ground_reference<=1e-9) return {};
    }
    cv::perspectiveTransform(route,route,H);
    return process_ground_border(route);
}

GuidancePath checked_candidate(const cv::Mat& binary,const StartLine& start,
    const std::vector<cv::Point2f>& ground,bool left_side,
    const cv::Mat& inverse,std::uint64_t frame,std::uint64_t time,int top,const RingPatch* patch_limit=nullptr,
    bool limit_left=true)
{
    GuidancePath out;
    out.result.frame=frame;out.result.timestamp_ms=time;out.result.target_y=kRingLookaheadNearY;
    out.reason="RING_NO_CENTER";
    if(binary.type()!=CV_8UC1 || !supported_image_size(binary.size())) return out;
    const auto pixels=ground_path_to_image(ground,inverse,binary.size());
    if(pixels.size()<2) return out;
    const auto a=patch_limit?patch_limit->points.front():cv::Point2f{};
    const auto b=patch_limit?patch_limit->points.back():cv::Point2f{};
    const auto white=[&](cv::Point p) {
        if(p.x<1 || p.x>binary.cols-2 || p.y<top || p.y>start.y) return false;
        // AP作为有限左边界，内V补边作为有限右边界，连线及三白窗不能穿越。
        if(patch_limit && p.y>=b.y && p.y<=a.y) {
            if(limit_left) {
                if((p.x-1-a.x)*(a.y-b.y)<=(b.x-a.x)*(a.y-p.y)) return false;
            } else if(a.y==b.y) {
                if(p.x+1>=std::min(a.x,b.x) && p.x-1<=std::max(a.x,b.x)) return false;
            } else {
                if((p.x+1-a.x)*(a.y-b.y)>=(b.x-a.x)*(a.y-p.y)) return false;
            }
        }
        const auto row=binary.ptr<unsigned char>(p.y);
        for(int dx=-1;dx<=1;++dx)
            if(row[p.x+dx]!=kRoadWhite || vehicle_occluded(p.x+dx,p.y,binary.size())) return false;
        return true;
    };
    const int visible=std::min(start.y,image_y(kVehicleTopY,binary.rows)-1);
    bool stopped=false;
    for(std::size_t i=1;i<pixels.size() && !stopped;++i)
    {
        auto a=pixels[i-1];const auto b=pixels[i];
        if(!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y)) break;
        if(out.center.empty() && a.y>start.y && b.y>start.y) continue;
        if(out.center.empty() && a.y>start.y && b.y<=start.y)
            a={a.x+(b.x-a.x)*(start.y-a.y)/(b.y-a.y),float(start.y)};
        cv::Point from(cvRound(a.x),cvRound(a.y)),to(cvRound(b.x),cvRound(b.y));
        // 只裁近端画外前缀；远端出ROI在交点停止，不能重新进入后继续。
        if(from.x<1 || from.x>binary.cols-2 || from.y<top || from.y>start.y) break;
        if(to.x<1 || to.x>binary.cols-2 || to.y<top || to.y>start.y)
        {
            if(!cv::clipLine(cv::Rect(1,top,binary.cols-2,start.y-top+1),from,to)) break;
            stopped=true;
        }
        cv::LineIterator line(binary,from,to,8);
        for(int k=0;k<line.count;++k,++line)
        {
            const auto q=line.pos();
            if(out.center.empty() && q.y>visible) continue;
            bool occluded=false;
            for(int dx=-1;dx<=1;++dx) occluded=occluded || vehicle_occluded(q.x+dx,q.y,binary.size());
            if(out.center.empty() && occluded) continue;
            if(!white(q)) {stopped=true;break;}
            if(out.center.empty() || out.center.back()!=cv::Point2f(q)) out.center.emplace_back(q);
            if(out.center.size()>=512) {stopped=true;break;}
        }
    }
    if(out.center.empty()) return out;
    out.path_source=left_side?PathSource::LeftNormal:PathSource::RightNormal;
    out.result.valid_rows=static_cast<int>(out.center.size());
    out.reason="RING_TARGET_MISSING";
    if(out.center.front().y<visible-(visible-kRingLookaheadNearY)/4)
    {out.reason="RING_NEAR_MISSING";return out;}
    cv::Point2f target{-1,-1};
    // 只在当前已核验的连续中线中取目标：优先55行，够不到时向近端扩大到80行。
    for(auto p:out.center)
        if(p.y>=kRingLookaheadNearY && p.y<=kRingTargetMaxY && (target.x<0 || p.y<target.y)) target=p;
    if(target.x<0) return out;
    out.result.valid=out.result.target_found=true;
    out.result.target_y=cvRound(target.y);
    out.result.center_x2=cvRound(2*target.x);
    out.result.deviation_x2=out.result.center_x2-binary.cols;
    out.result.source=out.path_source;
    out.reason=target.y==kRingLookaheadNearY?"RING_SELECTED_55":"RING_DYNAMIC_55_80";
    return out;
}

BorderTrace retained_border(const BorderTrace& raw,cv::Size size,bool left_side,bool keep_near=false)
{
    const auto path=process_border(raw,size);
    const auto corners=find_corner_candidates(calculate_border_turns(path),left_side);
    auto types=classify_corners(path,corners);
    // 出口跟近端通道，上角也作为截断点；不能跳过近端去跟角点后的横向支路。
    // 仅改变本次截段策略，复用公共Unknown角的近端截取及有效性检查。
    if(keep_near) for(auto& type:types) if(type==CornerType::Upper)type=CornerType::Unknown;
    return select_guidance_border({raw,path,corners,types},size);
}

// 第五阶段保留当前外边界的近端，至当前内V后接有限补边，再统一偏移生成环向中线。
// 不改二值图、不重扫图；只在可信观测前缀内定位V，不能越过Unknown接到回绕段。
BorderTrace inner_exit_border(const BorderTrace& raw,cv::Point v,const RingPatch& patch)
{
    BorderTrace out;
    if(v.x<0 || patch.reason!=RingPatchReason::Ready || patch.points.size()<2) return out;
    const auto count=observed_border_size(raw);
    std::size_t at=count;
    int closest=5;
    for(std::size_t i=0;i<count;++i) {
        const auto d=raw.points[i]-v;const int distance=d.dot(d);
        if(distance<closest) {closest=distance;at=i;}
        if(distance==0) break;
    }
    if(at==count) return out;
    const bool forward=patch.points.front()==cv::Point2f(v);
    if(!forward && patch.points.back()!=cv::Point2f(v)) return out;
    out.points.reserve(at+1+patch.points.size());
    out.points.insert(out.points.end(),raw.points.begin(),raw.points.begin()+at+1);
    for(std::size_t i=0;i<patch.points.size();++i) {
        const auto p=patch.points[forward?i:patch.points.size()-1-i];
        const cv::Point q(cvRound(p.x),cvRound(p.y));
        if(out.points.back()!=q) out.points.push_back(q);
    }
    out.stop_reason=BorderStopReason::ReachedLimit;
    return out;
}

// 环侧道路出画且法线退化时，取当前可见通道中点；画框不冒充实测边界。
// 只遍历已有外边界和每行一个侧缘像素，不另扫整图；后续仍核验整条中线三白。
BorderTrace visible_channel_center(const cv::Mat& binary,const BorderTrace& outer,const StartLine& start,
    bool outer_left)
{
    BorderTrace out;
    const int edge=outer_left?binary.cols-1:0;
    const auto cx=[&](int x) {return outer_left?binary.cols-1-x:x;};
    if((outer_left?start.right_x!=edge:start.left_x!=edge) || outer.points.size()<2) return out;
    std::array<int,240> rows;rows.fill(-1);
    for(std::size_t i=1;i<outer.points.size();++i) {
        cv::LineIterator line(binary,outer.points[i-1],outer.points[i],8);
        for(int j=0;j<line.count;++j,++line) {
            const auto p=line.pos();auto& x=rows[p.y];
            x=x<0?cx(p.x):std::min(x,cx(p.x));
        }
    }
    for(int y=start.y;y>=kRingLookaheadNearY;--y) {
        if(rows[y]<4 || road_pixel_at(binary,edge,y)!=kRoadWhite) break;
        out.points.emplace_back(cx((rows[y]+1)/2),y);
    }
    out.stop_reason=BorderStopReason::ReachedLimit;
    return out;
}

}

RingGuidanceFrame RingGuidance::update(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const cv::Mat& H, const cv::Mat& inverse,
    const DebugConfig& config, std::uint64_t number, std::uint64_t timestamp,
    int top_y, bool allow_entry, const RingPatchTuning& tuning,bool collect_candidates)
{
    RingGuidanceFrame output;
    if(!allow_entry && machine_.status().stage==RingPatchStage::Normal)
    {reset();return output;}
    output.ring=machine_.update(binary,start,left,right,timestamp,top_y,tuning);
    if(!output.active()) {exit_straight_=false;return output;}
    auto& ring=output.ring;
    auto& guidance=output.guidance;
    guidance.result.frame=number;guidance.result.timestamp_ms=timestamp;
    guidance.result.target_y=kRingLookaheadNearY;guidance.reason="RING_UNAVAILABLE";
    if(!start.valid || !valid_debug_config(config,binary.rows) ||
        ring.reason==RingFrameReason::BadInput || ring.reason==RingFrameReason::UntrustedBorder) return output;
    const auto stage=ring.status.stage;
    const bool ring_left=ring.status.side==RingSide::Left;
    const auto inner_side=ring.status.side,outer_side=ring_left?RingSide::Right:RingSide::Left;
    const auto& inner=ring_left?left:right;
    const auto& outer=ring_left?right:left;
    auto& turn_path=ring_left?output.candidate_left:output.candidate_right;
    auto& straight_path=ring_left?output.candidate_right:output.candidate_left;
    if(stage==RingPatchStage::Inside)
    {guidance.reason="RING_NORMAL_SCAN";return output;}
    const bool entry=stage==RingPatchStage::InitialEntry;
    const bool distant=stage==RingPatchStage::Discover;
    const bool approach=stage==RingPatchStage::FirstSeen;
    const bool leaving=stage==RingPatchStage::Leaving;
    if(!leaving)exit_straight_=false;
    else if(ring.features.outer_v.x>=0 && ring.reason==RingFrameReason::Ready)exit_straight_=true;
    const bool straight=distant || approach || (leaving && exit_straight_);
    output.selected_route=straight?RingRoute::Straight:ring_left?RingRoute::Left:RingRoute::Right;
    output.selected_boundary=straight?outer_side:inner_side;
    output.selection_reason=entry?(ring_left?"ENTRY_KEEP_LEFT":"ENTRY_KEEP_RIGHT"):
        leaving?(straight?"EXIT_STRAIGHT":ring_left?"EXIT_TURN_LEFT":"EXIT_TURN_RIGHT"):
        distant?(ring_left?"APPROACH_RIGHT_55":"APPROACH_LEFT_55"):
        approach?"APPROACH_STRAIGHT":ring_left?"INNER_EXIT_LEFT":"INNER_EXIT_RIGHT";
    const auto candidate=[&](const BorderTrace& segment,bool left_side,const RingPatch* limit=nullptr,
                             bool limit_left=true) {
        const auto ground=anchor_center(normal_center(segment,left_side,H,binary.size(),top_y,start.y),
            start,H,inverse,binary.size());
        return checked_candidate(binary,start,ground,left_side,inverse,number,timestamp,top_y,limit,limit_left);
    };
    // 第六阶段先延续环向出口弯；本帧出环V确认后才锁定直行，失效不退回环内支路。
    // 板端只计算当前路线，离线双候选不参与选择。
    if(straight) {
        const bool ap_limit=approach && ring.patch.reason==RingPatchReason::Ready &&
            ring.patch.points.size()>1 && ring.patch.points.front().y>ring.patch.points.back().y;
        const auto outer_segment=retained_border(outer,binary.size(),!ring_left,true);
        straight_path=candidate(outer_segment,!ring_left,ap_limit?&ring.patch:nullptr,ring_left);
        // 出口环侧裁出画、只剩近处白段时，复用当前可见通道及有限补边限位。
        const bool clipped=ring_left?start.left_x==0:start.right_x==binary.cols-1;
        if(leaving && !straight_path.result.valid && clipped &&
            inner.frame_edge_samples>0 && inner.invalid_samples==inner.frame_edge_samples) {
            const auto visible=visible_channel_center(binary,outer_segment,start,!ring_left);
            const auto ground=process_ground_border(project_border_to_ground(
                visible,H,{0,top_y,binary.cols,start.y-top_y+1},binary.size()));
            const RingPatch* limit=ring.patch.reason==RingPatchReason::Ready && ring.patch.points.size()>1?
                &ring.patch:nullptr;
            auto continued=checked_candidate(binary,start,ground,!ring_left,inverse,number,timestamp,top_y,limit,ring_left);
            if(continued.result.valid) {
                straight_path=std::move(continued);
                output.selection_reason="EXIT_STRAIGHT_VISIBLE";
            }
        }
        if(approach && !ap_limit)output.selection_reason=ring_left?"APPROACH_RIGHT_P_MISSING":"APPROACH_LEFT_P_MISSING";
        if(distant && straight_path.result.target_y!=kRingLookaheadNearY) {
            straight_path.result.valid=straight_path.result.target_found=false;
            straight_path.result.source=PathSource::None;
            straight_path.reason="RING_APPROACH_55_MISSING";
        }
        // 新游程只负责提前发现；A/P尚未确认时，不能以不可用单边路线抢占普通寻迹。
        if(distant && ring.discovery_by_runs && !straight_path.result.valid) {reset();return {};}
        if(leaving && ring.features.outer_v.x<0 && !ring.v_departing && !straight_path.result.valid) {
            straight_path.reason="RING_EXIT_V_MISSING";
        }
        if(collect_candidates) turn_path=candidate(retained_border(inner,binary.size(),ring_left),ring_left);
        guidance=straight_path;
        return output;
    }
    if(stage==RingPatchStage::InnerExit && ring.features.inner_v.x>=0) {
        // 保留同一环向通道的可信近端，补边作为外侧限位参与逐点拟合校验。
        // 环侧边界画外时，由当前外边界至内V、接有限补边统一生成中线。
        output.selection_reason="INNER_EXIT_NEAR_PATCH";
        turn_path=candidate(retained_border(inner,binary.size(),ring_left),ring_left,&ring.patch,!ring_left);
        if(!turn_path.result.valid) {
            const auto patched=inner_exit_border(outer,ring.features.inner_v,ring.patch);
            turn_path=candidate(patched,!ring_left,&ring.patch,!ring_left);
            output.selected_boundary=outer_side;
            output.selection_reason="INNER_EXIT_PATCH";
            if(!turn_path.result.valid) {
                const auto visible=visible_channel_center(binary,patched,start,!ring_left);
                const auto ground=process_ground_border(project_border_to_ground(
                    visible,H,{0,top_y,binary.cols,start.y-top_y+1},binary.size()));
                turn_path=checked_candidate(binary,start,ground,!ring_left,inverse,number,timestamp,
                    top_y,&ring.patch,!ring_left);
                output.selection_reason="INNER_EXIT_VISIBLE_PATCH";
            }
        }
        if(collect_candidates)
            straight_path=candidate(retained_border(outer,binary.size(),!ring_left),!ring_left);
        guidance=turn_path;
        return output;
    }
    auto segment=retained_border(inner,binary.size(),ring_left);
    turn_path=candidate(segment,ring_left);
    // 出环转弯时环侧边界可能刚出画，只剩两三个可信点。仅以本帧连续白色画框作可见界限，
    // 不把画外当实测道路，也不越过黑/Unknown；仍完整核验偏移后的中线和目标。
    const auto observed=observed_border_size(inner);
    if(leaving && !turn_path.result.valid && observed && inner.frame_edge_samples>0 &&
        inner.invalid_samples==inner.frame_edge_samples &&
        (ring_left?inner.points[observed-1].x<=1:inner.points[observed-1].x>=binary.cols-2)) {
        BorderTrace visible;
        visible.points.assign(inner.points.begin(),inner.points.begin()+observed);
        const int edge=ring_left?0:binary.cols-1,neighbour=ring_left?1:binary.cols-2;
        for(int y=visible.points.back().y-1;y>=kRingLookaheadNearY;--y) {
            if(road_pixel_at(binary,edge,y)!=kRoadWhite || road_pixel_at(binary,neighbour,y)!=kRoadWhite)break;
            visible.points.emplace_back(edge,y);
        }
        visible.stop_reason=BorderStopReason::ReachedLimit;
        auto continued=candidate(visible,ring_left);
        if(continued.result.valid && (ring_left?continued.result.center_x2<start.left_x+start.right_x:
            continued.result.center_x2>start.left_x+start.right_x)) {
            turn_path=std::move(continued);
            output.selection_reason=ring_left?"EXIT_TURN_LEFT_VISIBLE":"EXIT_TURN_RIGHT_VISIBLE";
        }
    }
    // 近端环侧边界画外/过短时，用当前V沿环向重获同一外环，绝不改跟直行支路。
    if(entry && !turn_path.result.valid &&
        (segment.points.empty() || segment.points.front().y-segment.points.back().y<start.y-kRingTargetMaxY) &&
        ring.features.entry_v.x>=0) {
        ring.outer_trace=trace_ring_outer(binary,ring.features.entry_v,ring.status.side,top_y,start.y);
        auto reacquired=candidate(ring.outer_trace,!ring_left);
        if(reacquired.result.valid) {
            turn_path=std::move(reacquired);
            output.selected_boundary=outer_side;
            output.selection_reason=ring_left?"LEFT_OUTER_REACQUIRED":"RIGHT_OUTER_REACQUIRED";
        }
        // 环侧裁出画面时，固定车道宽度的法线可能落到画外。
        // 将有限补边接到本帧V外环，只取连续可见白区中点，仍逐点核验补边限位及三白窗。
        else if(inner.frame_edge_samples>0 && inner.invalid_samples==inner.frame_edge_samples &&
            ring.patch.reason==RingPatchReason::Ready && ring.patch.points.size()>1 &&
            ring.outer_trace.points.size()>1) {
            BorderTrace joined;
            joined.points.reserve(ring.patch.points.size()+ring.outer_trace.points.size());
            for(auto p:ring.patch.points)joined.points.emplace_back(cvRound(p.x),cvRound(p.y));
            joined.points.insert(joined.points.end(),ring.outer_trace.points.begin(),ring.outer_trace.points.end());
            const auto visible=visible_channel_center(binary,joined,start,!ring_left);
            const auto ground=process_ground_border(project_border_to_ground(
                visible,H,{0,top_y,binary.cols,start.y-top_y+1},binary.size()));
            auto continued=checked_candidate(binary,start,ground,!ring_left,inverse,number,timestamp,
                top_y,&ring.patch,!ring_left);
            if(continued.result.valid && (ring_left?
                continued.result.center_x2<start.left_x+start.right_x:
                continued.result.center_x2>start.left_x+start.right_x)) {
                turn_path=std::move(continued);
                output.selected_boundary=outer_side;
                output.selection_reason=ring_left?"LEFT_ENTRY_VISIBLE_PATCH":"RIGHT_ENTRY_VISIBLE_PATCH";
            }
        }
        if(!turn_path.result.valid)ring.outer_trace={};
    }
    if(entry && ring.features.entry_v.x<0 && !ring.v_departing) {
        turn_path.result.valid=turn_path.result.target_found=false;
        turn_path.result.source=PathSource::None;
        turn_path.reason="RING_ENTRY_V_MISSING";
    }
    if(collect_candidates)
        straight_path=candidate(retained_border(outer,binary.size(),!ring_left),!ring_left);
    guidance=turn_path;
    return output;
}

void draw_ring_guidance(cv::Mat& image, const RingGuidanceFrame& frame)
{
    if (image.empty() || image.type()!=CV_8UC3) return;
    const auto draw=[&](const std::vector<cv::Point2f>& points,cv::Scalar color) {
        std::vector<cv::Point> pixels;
        for (auto p:points) pixels.emplace_back(cvRound(p.x),cvRound(p.y));
        if (pixels.size()>1) cv::polylines(image,pixels,false,color,1,cv::LINE_8);
    };
    if (frame.ring.reason==RingFrameReason::Ready) draw(frame.ring.patch.points,{0,255,0});
    if(frame.ring.outer_trace.points.size()>1)
        cv::polylines(image,frame.ring.outer_trace.points,false,{255,255,0},1,cv::LINE_8);
    draw(frame.candidate_left.center,{130,40,130});
    draw(frame.candidate_right.center,{0,140,200});
    draw(frame.guidance.center,{0,0,255});
    const auto& target=frame.guidance.result;
    if (target.valid && target.target_found)
        cv::circle(image,{target.center_x2,2*target.target_y},4,{255,100,0},cv::FILLED,cv::LINE_8,1);
}
}
