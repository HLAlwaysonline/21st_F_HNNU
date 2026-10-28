#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cstring>
#include <sstream>

namespace vision {
const std::array<const char*,28>& ring_tuning_keys() {
    static const std::array<const char*,28> keys{{
        "confirm_1","a_drop","p_prominence","island_width","outer_tolerance","p_exit_margin","p_track_step",
        "confirm_2","entry_move","confirm_3","first_exit_move",
        "confirm_4","turn_move","turn_near","turn_frame","turn_recover","turn_inner","turn_arc_mm",
        "confirm_5","inside_move","confirm_6","exit_near","exit_recover","outlet_support","exit_arc_mm",
        "confirm_7","leave_clear_ms","leave_reach"}};
    return keys;
}
int* ring_tuning_parameter(RingPatchTuning& t,const char* key,int& maximum) {
    if(!key) return nullptr;
    if(std::strlen(key)==9 && std::strncmp(key,"confirm_",8)==0 && key[8]>='1' && key[8]<='7')
    { maximum=2000;return &t.confirm_ms[key[8]-'0']; }
#define FIELD(name,limit) if(std::strcmp(key,#name)==0) {maximum=limit;return &t.name;}
    FIELD(a_drop,80) FIELD(p_prominence,80) FIELD(island_width,120) FIELD(outer_tolerance,40)
    FIELD(p_exit_margin,30) FIELD(p_track_step,80)
    FIELD(entry_move,80) FIELD(first_exit_move,80)
    FIELD(turn_move,80) FIELD(turn_near,90) FIELD(turn_recover,80) FIELD(turn_inner,90) FIELD(turn_frame,80)
    FIELD(inside_move,80) FIELD(exit_near,90) FIELD(exit_recover,80) FIELD(outlet_support,30)
    FIELD(leave_clear_ms,5000) FIELD(leave_reach,90) FIELD(turn_arc_mm,1000) FIELD(exit_arc_mm,1000)
#undef FIELD
    return nullptr;
}
bool set_ring_tuning_parameter(RingPatchTuning& t,const char* key,int value) {
    int maximum=0;auto p=ring_tuning_parameter(t,key,maximum);
    if(!p || value<(std::strcmp(key,"p_exit_margin")==0?3:1) || value>maximum) return false;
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
    std::uint64_t frame,std::uint64_t timestamp,int top_y) {
    RingDebugFrame f;
    f.start=find_start_line(binary,config.bottom_skip,config.min_width);
    trace_borders(binary,f.start,f.left,f.right,top_y);
    f.result=guidance_.update(binary,f.start,f.left,f.right,H,inverse,config,frame,timestamp,top_y,true,tuning);
    if(f.result.active()) f.reason=f.result.guidance.reason;
    else {
        const auto ap=locate_ring_ap(binary,f.start,f.left,f.right,RingSide::Left,top_y,tuning);
        f.result.ring.features=ap.features;
        f.result.guidance.result.frame=frame;f.result.guidance.result.timestamp_ms=timestamp;
        f.reason=std::string("WAIT_LEFT_")+ring_ap_reason_name(ap.reason);
    }
    return f;
}
std::string ring_debug_json(const RingDebugFrame& f) {
    const auto& ring=f.result;const auto& t=ring.guidance.result;const auto& p=ring.ring.features;
    const cv::Point points[]={p.a,p.p,p.inner_v,p.outer_v,p.inner_break,p.outer_break,p.exit_anchor};
    const char* labels[]={"A","P","IV","OV","IB","OB","X"};
    std::ostringstream s;
    s<<"{\"source\":\"board\",\"stage\":"<<static_cast<unsigned>(ring.ring.status.stage)
     <<",\"frame\":"<<t.frame<<",\"timestamp_ms\":"<<t.timestamp_ms
     <<",\"reason\":\""<<f.reason<<"\",\"valid\":"<<(t.valid?"true":"false")
     <<",\"deviation\":"<<t.deviation_x2/2.0<<",\"target_y\":"<<t.target_y
     <<",\"center_points\":"<<ring.guidance.center.size()<<",\"patch_points\":"<<ring.ring.patch.points.size()
     <<",\"a_held\":"<<(p.a_held?"true":"false")<<",\"features\":{";
    for(int i=0;i<7;++i) {if(i)s<<',';s<<'"'<<labels[i]<<"\":["<<points[i].x<<','<<points[i].y<<']';}
    s<<"}}";return s.str();
}
void draw_ring_debug(cv::Mat& overlay,const RingDebugFrame& f) {
    for(int side=0;side<2;++side) {
        const auto& b=side?f.right:f.left;const auto n=observed_border_size(b);
        if(n>1) cv::polylines(overlay,std::vector<cv::Point>(b.points.begin(),b.points.begin()+n),false,
            side?cv::Scalar(255,255,0):cv::Scalar(255,0,255),1,cv::LINE_8);
    }
    draw_ring_guidance(overlay,f.result);
    const auto& p=f.result.ring.features;
    const cv::Point points[]={p.a,p.p,p.inner_v,p.outer_v,p.inner_break,p.outer_break,p.exit_anchor};
    const char* labels[]={p.a_held?"A*":"A","P","IV","OV","IB","OB","X"};
    for(int i=0;i<7;++i) if(points[i].x>=0) {
        cv::circle(overlay,points[i],1,{0,255,255},cv::FILLED);
        cv::putText(overlay,labels[i],points[i]+cv::Point(2,-2),cv::FONT_HERSHEY_SIMPLEX,.22,{0,255,255},1);
    }
    const auto& t=f.result.guidance.result;
    cv::putText(overlay,"BOARD RING "+std::to_string(static_cast<unsigned>(f.result.ring.status.stage))+
        " F"+std::to_string(t.frame),{2,8},cv::FONT_HERSHEY_SIMPLEX,.25,{0,255,255},1);
}
}
