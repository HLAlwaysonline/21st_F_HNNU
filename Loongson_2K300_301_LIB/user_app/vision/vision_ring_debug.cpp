#include "vision_ring_debug.hpp"
#include "vision_lookahead.hpp"
#include <opencv2/imgproc.hpp>
#include <cstring>
#include <sstream>
#include <iomanip>

namespace vision {
const std::array<const char*,21>& ring_tuning_keys() {
    static const std::array<const char*,21> keys{{
        "confirm_1","a_drop","p_prominence","island_width","outer_tolerance","a_near_y",
        "confirm_2","p_exit_margin","p_track_step",
        "confirm_3","entry_move","entry_track_step",
        "confirm_4","inner_v_prominence",
        "confirm_5","inner_move","inner_track_step",
        "confirm_6","outer_move","outer_track_step","exit_p_track_step"}};
    return keys;
}
int* ring_tuning_parameter(RingPatchTuning& t,const char* key,int& maximum) {
    if(!key) return nullptr;
    if(std::strlen(key)==9 && std::strncmp(key,"confirm_",8)==0 && key[8]>='1' && key[8]<='6')
    { maximum=2000;return &t.confirm_ms[key[8]-'0']; }
#define FIELD(name,limit) if(std::strcmp(key,#name)==0) {maximum=limit;return &t.name;}
    FIELD(a_drop,80) FIELD(p_prominence,80) FIELD(island_width,120) FIELD(outer_tolerance,40)
    FIELD(a_near_y,84)
    FIELD(p_exit_margin,30) FIELD(p_track_step,80)
    FIELD(entry_move,80) FIELD(entry_track_step,80) FIELD(inner_v_prominence,80)
    FIELD(inner_move,80) FIELD(inner_track_step,80)
    FIELD(outer_move,80) FIELD(outer_track_step,80) FIELD(exit_p_track_step,80)
#undef FIELD
    return nullptr;
}
bool set_ring_tuning_parameter(RingPatchTuning& t,const char* key,int value) {
    int maximum=0;auto p=ring_tuning_parameter(t,key,maximum);
    const int minimum=std::strcmp(key,"a_near_y")==0?25:std::strcmp(key,"p_exit_margin")==0?3:1;
    if(!p || value<minimum || value>maximum) return false;
    *p=value;return true;
}
std::string ring_tuning_json(const RingPatchTuning& tuning) {
    auto copy=tuning;std::ostringstream s;s<<'{';bool first=true;
    for(auto key:ring_tuning_keys()) {
        int maximum=0;auto value=ring_tuning_parameter(copy,key,maximum);
        if(!first)s<<',';
        first=false;s<<'"'<<key<<"\":"<<*value;
    }
    s<<'}';return s.str();
}
RingDebugFrame RingDebugProcessor::update(const cv::Mat& binary,const DebugConfig& config,
    const RingPatchTuning& tuning,const cv::Mat& H,const cv::Mat& inverse,
    std::uint64_t frame,std::uint64_t timestamp,int top_y,bool collect_candidates) {
    RingDebugFrame f;
    f.start=find_start_line(binary,config.bottom_skip,config.min_width);
    trace_borders(binary,f.start,f.left,f.right,top_y);
    f.result=guidance_.update(binary,f.start,f.left,f.right,H,inverse,config,frame,timestamp,top_y,true,tuning,collect_candidates);
    if(f.result.ring.status.side==RingSide::Right) {
        f.result.guidance.result.frame=frame;f.result.guidance.result.timestamp_ms=timestamp;
        f.reason="RIGHT_CLASSIFIED_NOT_ENABLED";
    }
    else if(!f.result.active() || f.result.ring.status.stage==RingPatchStage::Inside) {
        // 普通道路/环内使用主程序相同的边界处理和中线选择，不重复扫图。
        const auto lp=process_border(f.left,binary.size()),rp=process_border(f.right,binary.size());
        const auto lc=find_corner_candidates(calculate_border_turns(lp),true),
            rc=find_corner_candidates(calculate_border_turns(rp),false);
        const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
        auto selected=config;selected.lookahead=f.start.y-kRingLookaheadNearY;
        const auto road=make_road_trace(f.left,f.right,lp,rp,f.start,binary.cols,selected,top_y);
        f.result.guidance=select_guidance_path(binary,f.start,road,{},
            {f.left,lp,lc,lt},{f.right,rp,rc,rt},H,inverse,selected,frame,timestamp,top_y);
        const bool inside=f.result.ring.status.stage==RingPatchStage::Inside;
        f.result.selection_reason=inside?"INSIDE_NORMAL_55":"NORMAL_55";
        f.result.selected_boundary=RingSide::None;
        f.reason=std::string(inside?"INSIDE_55_":"NORMAL_55_")+f.result.guidance.reason;
    }
    else f.reason=f.result.guidance.reason;
    return f;
}
std::string ring_debug_json(const RingDebugFrame& f,bool board) {
    const auto& ring=f.result;const auto& t=ring.guidance.result;const auto& p=ring.ring.features;
    const cv::Point points[]={p.a,p.p,p.entry_v,p.inner_v,p.outer_v};
    const char* labels[]={"A","P","V","IV","OV"};
    const char* side=ring.ring.status.side==RingSide::Left?"left":ring.ring.status.side==RingSide::Right?"right":"none";
    std::ostringstream s;
    s<<"{\"source\":\""<<(board?"board":"offline")<<"\",\"stage\":"<<static_cast<unsigned>(ring.ring.status.stage)
     <<",\"side\":\""<<side<<'"'
     <<",\"frame\":"<<t.frame<<",\"timestamp_ms\":"<<t.timestamp_ms
     <<",\"reason\":\""<<f.reason<<"\",\"valid\":"<<(t.valid?"true":"false")
     <<",\"deviation\":"<<t.deviation_x2/2.0<<",\"target_y\":"<<t.target_y
     <<",\"center_points\":"<<ring.guidance.center.size()<<",\"patch_points\":"<<ring.ring.patch.points.size()
     <<",\"outer_points\":"<<observed_border_size(ring.ring.outer_trace)
     <<",\"a_held\":"<<(p.a_held?"true":"false")
     <<",\"p_held\":"<<(p.p_held?"true":"false")<<",\"features\":{";
    for(int i=0;i<5;++i) {if(i)s<<',';s<<'"'<<labels[i]<<"\":["<<points[i].x<<','<<points[i].y<<']';}
    s<<"},\"selected_boundary\":\""<<(ring.selected_boundary==RingSide::Left?"Left":
        ring.selected_boundary==RingSide::Right?"Right":"None")
     <<"\",\"selected_route\":\""<<(ring.selected_route==RingRoute::Left?"left":
        ring.selected_route==RingRoute::Straight?"straight":"none")
     <<"\",\"selection_reason\":\""<<ring.selection_reason<<'"'
     <<",\"candidate_left_points\":"<<ring.candidate_left.center.size()
     <<",\"candidate_right_points\":"<<ring.candidate_right.center.size()
     <<",\"target_x\":"<<t.center_x2*.5;
    if(!board) {
        const auto points_json=[&](const char* name,const std::vector<cv::Point2f>& path) {
            s<<",\""<<name<<"\":[";
            for(std::size_t i=0;i<path.size();++i) {if(i)s<<',';s<<'['<<path[i].x<<','<<path[i].y<<']';}
            s<<']';
        };
        s<<std::fixed<<std::setprecision(2);
        points_json("candidate_left",ring.candidate_left.center);
        points_json("candidate_right",ring.candidate_right.center);
        points_json("center",ring.guidance.center);
    }
    s<<'}';return s.str();
}
void draw_ring_debug(cv::Mat& overlay,const RingDebugFrame& f) {
    for(int side=0;side<2;++side) {
        const auto& b=side?f.right:f.left;const auto n=observed_border_size(b);
        if(n>1) cv::polylines(overlay,std::vector<cv::Point>(b.points.begin(),b.points.begin()+n),false,
            side?cv::Scalar(255,255,0):cv::Scalar(255,0,255),1,cv::LINE_8);
    }
    draw_ring_guidance(overlay,f.result);
    const auto& outer=f.result.ring.outer_trace;
    const auto n=observed_border_size(outer);
    if(n>1) cv::polylines(overlay,std::vector<cv::Point>(outer.points.begin(),outer.points.begin()+n),
        false,{255,160,0},1,cv::LINE_8);
    const auto& p=f.result.ring.features;
    const cv::Point points[]={p.a,p.p,p.entry_v,p.inner_v,p.outer_v};
    const char* labels[]={p.a_held?"A*":"A",p.p_held?"P*":"P","V","IV","OV"};
    for(int i=0;i<5;++i) if(points[i].x>=0) {
        cv::circle(overlay,points[i],1,{0,255,255},cv::FILLED);
        cv::putText(overlay,labels[i],points[i]+cv::Point(2,-2),cv::FONT_HERSHEY_SIMPLEX,.22,{0,255,255},1);
    }
    const auto& t=f.result.guidance.result;
    cv::putText(overlay,"RING "+std::to_string(static_cast<unsigned>(f.result.ring.status.stage))+
        " F"+std::to_string(t.frame),{2,8},cv::FONT_HERSHEY_SIMPLEX,.25,{0,255,255},1);
}
}
