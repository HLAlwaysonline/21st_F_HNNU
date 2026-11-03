#include "vision_main_path.hpp"

namespace vision {
MainPathFrame MainPathProcessor::update(const cv::Mat& binary,const DebugConfig& config,
    const cv::Mat& H,const cv::Mat& inverse,std::uint64_t number,std::uint64_t timestamp,
    int top,const RingPatchTuning& tuning,bool bypass_active,bool bypass_enabled) {
    MainPathFrame f;
    f.start=find_start_line(binary,config.bottom_skip,config.min_width);
    trace_borders(binary,f.start,f.left,f.right,top);
    f.board=board_.update(binary,f.start,number,timestamp,top);
    const bool preparing=bypass_enabled && f.board.observed && f.board.confirmed;
    if(bypass_active) {ring_.reset();cross_={};predictor_={};lookahead_={};}
    else f.ring=ring_.update(binary,f.start,f.left,f.right,H,inverse,config,number,timestamp,
        top,cross_.phase()==CrossPhase::Normal && !preparing,tuning);
    if(f.ring.active()) {
        cross_={};predictor_={};lookahead_={};
        if(f.ring.ring.status.stage!=RingPatchStage::Inside)return f;
    }
    f.left_path=process_border(f.left,binary.size());
    f.right_path=process_border(f.right,binary.size());
    f.left_corners=find_corner_candidates(calculate_border_turns(f.left_path),true);
    f.right_corners=find_corner_candidates(calculate_border_turns(f.right_path),false);
    f.left_types=classify_corners(f.left_path,f.left_corners);
    f.right_types=classify_corners(f.right_path,f.right_corners);
    f.trace=make_road_trace(f.left,f.right,f.left_path,f.right_path,f.start,binary.cols,config,top);
    const GuidanceBorder left{f.left,f.left_path,f.left_corners,f.left_types},
        right{f.right,f.right_path,f.right_corners,f.right_types};
    auto& guidance=f.ring.guidance;
    auto selected=config;
    if(f.ring.active()) {
        selected.lookahead=f.start.y-kRingLookaheadNearY;
        guidance=select_guidance_path(binary,f.start,f.trace,{},left,right,H,inverse,
            selected,number,timestamp,top);
        f.ring.selection_reason="INSIDE_NORMAL_55";
    } else if(bypass_active || (preparing && cross_.phase()==CrossPhase::Normal)) {
        guidance=select_guidance_path(binary,f.start,f.trace,{},left,right,H,inverse,config,number,timestamp,top);
    } else {
        guidance=lookahead_.select(binary,f.start,f.trace,cross_,f.cross,left,right,H,inverse,
            config,number,timestamp,top);
        if(guidance.result.target_y>=top && guidance.result.target_y<=f.start.y)
            selected.lookahead=f.start.y-guidance.result.target_y;
        predictor_.update(binary,f.start,f.cross,selected,guidance,top);
    }
    return f;
}
}
