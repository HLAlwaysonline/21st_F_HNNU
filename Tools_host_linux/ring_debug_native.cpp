// PC-only bridge to the car's actual C++ vision modules. No motor/network code.
#include "vision_ring_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cstring>
#include <cstdio>
#include <sstream>
#include <new>

namespace {
struct Engine {
    vision::RingGuidance guidance;
    vision::RingPatchTuning tuning;
    vision::DebugConfig config=vision::camera_debug_config();
    std::uint64_t frame=0;
    cv::Mat H=vision::make_ground_homography({
        {67.245f,62.945f},{88.815f,62.285f},{92.115f,74.235f},{64.70f,75.575f}},
        200.0f,125.0f,{160,120});
    cv::Mat inverse;
    Engine() { if(!H.empty()) cv::invert(H,inverse); }
};
int* parameter(Engine& e,const char* key,int& maximum) {
    maximum=120;
    if(std::strlen(key)==9 && std::strncmp(key,"confirm_",8)==0 && key[8]>='1' && key[8]<='7')
    { maximum=2000;return &e.tuning.confirm_ms[key[8]-'0']; }
#define FIELD(name,limit) if(std::strcmp(key,#name)==0) {maximum=limit;return &e.tuning.name;}
    FIELD(a_drop,80) FIELD(p_prominence,80) FIELD(island_width,120) FIELD(outer_tolerance,40)
    FIELD(p_exit_margin,30) FIELD(p_track_step,80)
    FIELD(entry_move,80) FIELD(first_exit_move,80)
    FIELD(turn_move,80) FIELD(turn_near,90) FIELD(turn_recover,80) FIELD(turn_inner,90) FIELD(turn_frame,80)
    FIELD(inside_move,80) FIELD(exit_near,90) FIELD(exit_recover,80) FIELD(outlet_support,30)
    FIELD(leave_clear_ms,5000) FIELD(leave_reach,90) FIELD(turn_arc_mm,1000) FIELD(exit_arc_mm,1000)
#undef FIELD
    return nullptr;
}
}

extern "C" {
void* rd_create() noexcept { try{return new Engine;} catch(...){return nullptr;} }
void rd_destroy(void* handle) noexcept {delete static_cast<Engine*>(handle);}
int rd_get(void* handle,const char* key) noexcept {
    if(!handle || !key) return -1;
    int maximum;auto p=parameter(*static_cast<Engine*>(handle),key,maximum);return p?*p:-1;
}
int rd_set(void* handle,const char* key,int value) noexcept {
    if(!handle || !key) return 0;
    int maximum;auto p=parameter(*static_cast<Engine*>(handle),key,maximum);
    if(!p || value<1 || value>maximum) return 0;
    if(std::strcmp(key,"p_exit_margin")==0 && value<3) return 0;
    *p=value;return 1;
}
int rd_scan(void* handle,int bottom,int width,int shift) noexcept {
    if(!handle || bottom<0 || bottom>64 || width<1 || width>160 || shift<1 || shift>160) return 0;
    auto& e=*static_cast<Engine*>(handle);
    e.config.bottom_skip=bottom;e.config.min_width=width;e.config.max_shift=shift;return 1;
}
void rd_reset(void* handle) noexcept {
    if(handle) {auto& e=*static_cast<Engine*>(handle);e.guidance.reset();e.frame=0;}
}
int rd_frame(void* handle,const unsigned char* pixels,int length,std::uint64_t timestamp,
             unsigned char* output,int output_length,char* info,int capacity) noexcept {
    if(!handle || !pixels || length!=160*120 || !output || output_length!=160*120*3 || !info || capacity<2048) return 0;
    try {
        using namespace vision;
        auto& e=*static_cast<Engine*>(handle);
        for(int i=0;i<length;++i) if(pixels[i]!=0 && pixels[i]!=255) return 0;
        const cv::Mat image(120,160,CV_8UC1,const_cast<unsigned char*>(pixels));
        auto config=e.config;config.lookahead=119-config.bottom_skip-55;
        const auto start=find_start_line(image,config.bottom_skip,config.min_width);
        BorderTrace l,r;trace_borders(image,start,l,r,25);
        auto ring=e.guidance.update(image,start,l,r,e.H,e.inverse,config,++e.frame,timestamp,25,true,e.tuning);
        std::string reason=ring.guidance.reason;
        if(!ring.active()) {
            const auto ap=locate_ring_ap(image,start,l,r,RingSide::Left,25,e.tuning);
            ring.ring.features=ap.features;
            reason=std::string("WAIT_LEFT_")+ring_ap_reason_name(ap.reason);
            const auto lp=process_border(l,image.size()),rp=process_border(r,image.size());
            const auto trace=make_road_trace(l,r,lp,rp,start,160,config,25);
            ring.guidance=select_guidance_path(image,start,trace,{},
                {l,lp,{},{}},{r,rp,{},{}},e.H,e.inverse,config,e.frame,timestamp,25);
        }
        cv::Mat overlay(120,160,CV_8UC3,output);cv::cvtColor(image,overlay,cv::COLOR_GRAY2BGR);
        for(int side=0;side<2;++side) {
            const auto& border=side?r:l;
            const auto n=observed_border_size(border);
            if(n>1) cv::polylines(overlay,std::vector<cv::Point>(border.points.begin(),border.points.begin()+n),
                false,side?cv::Scalar(255,255,0):cv::Scalar(255,0,255),1,cv::LINE_8);
        }
        if(ring.active()) draw_ring_guidance(overlay,ring);
        else {
            std::vector<cv::Point> center;
            for(auto p:ring.guidance.center) center.emplace_back(cvRound(p.x),cvRound(p.y));
            if(center.size()>1) cv::polylines(overlay,center,false,{0,0,255},1,cv::LINE_8);
            const auto& t=ring.guidance.result;
            if(t.valid && t.target_found) cv::circle(overlay,{t.center_x2/2,t.target_y},2,{255,100,0},cv::FILLED);
        }
        const auto& f=ring.ring.features;
        const cv::Point points[]={f.a,f.p,f.inner_v,f.outer_v,f.inner_break,f.outer_break,f.exit_anchor};
        const char* labels[]={"A","P","IV","OV","IB","OB","X"};
        std::ostringstream s;
        const auto& result=ring.guidance.result;
        s<<"{\"stage\":"<<static_cast<int>(ring.ring.status.stage)
         <<",\"frame\":"<<e.frame<<",\"reason\":\""<<reason<<"\",\"valid\":"<<(result.valid?"true":"false")
         <<",\"deviation\":"<<result.deviation_x2/2.0<<",\"target_y\":"<<result.target_y
         <<",\"center_points\":"<<ring.guidance.center.size()<<",\"patch_points\":"<<ring.ring.patch.points.size()
         <<",\"a_held\":"<<(f.a_held?"true":"false")
         <<",\"features\":{";
        for(int i=0;i<7;++i) {
            if(i) s<<',';
            s<<'"'<<labels[i]<<"\":["<<points[i].x<<','<<points[i].y<<']';
            if(points[i].x>=0) {
                cv::circle(overlay,points[i],1,{0,255,255},cv::FILLED);
                cv::putText(overlay,i==0 && f.a_held?"A*":labels[i],points[i]+cv::Point(2,-2),cv::FONT_HERSHEY_SIMPLEX,0.22,{0,255,255},1);
            }
        }
        s<<"}}";const auto text=s.str();
        if(text.size()>=static_cast<std::size_t>(capacity)) return 0;
        std::memcpy(info,text.c_str(),text.size()+1);return 1;
    } catch(...) {return 0;}
}
}
