// PC-only C ABI. No board socket, main pipeline, odometry fabrication or motor output.
#include "vision_board_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cstring>
#include <sstream>
namespace {
struct Engine {
    vision::BoardDebugProcessor processor;
    vision::BoardDebugTuning tuning;
    vision::BoardDirection direction=vision::BoardDirection::Left;
    std::uint64_t frame=0;
};
}
extern "C" {
void* bd_create() noexcept {try {return new Engine;}catch(...) {return nullptr;}}
void bd_destroy(void* p) noexcept {delete static_cast<Engine*>(p);}
void bd_reset(void* p) noexcept {if(p) {auto& e=*static_cast<Engine*>(p);e.processor.reset();e.frame=0;}}
int bd_configure(void* p,int right,int near,int side,int bottom,int lost,int recover) noexcept {
    if(!p || (right!=0 && right!=1) || near<25 || near>=bottom || bottom>87 || side<5 || side>50 ||
        lost<120 || lost>1000 || recover<200 || recover>3000)return 0;
    auto& e=*static_cast<Engine*>(p);e.direction=right?vision::BoardDirection::Right:vision::BoardDirection::Left;
    e.tuning={near,side,bottom,lost,recover};bd_reset(p);return 1;
}
int bd_frame(void* p,const unsigned char* pixels,int length,std::uint64_t ms,
    unsigned char* output,int output_length,char* info,int capacity) noexcept {
    if(!p || !pixels || length!=19200 || !output || output_length!=57600 || !info || capacity<2048)return 0;
    try {
        auto& e=*static_cast<Engine*>(p);
        const cv::Mat image(120,160,CV_8UC1,const_cast<unsigned char*>(pixels));
        const auto f=e.processor.update(image,++e.frame,ms,e.direction,e.tuning);
        cv::Mat overlay(120,160,CV_8UC3,output);cv::cvtColor(image,overlay,cv::COLOR_GRAY2BGR);
        vision::draw_board_debug(overlay,f,e.tuning);
        std::ostringstream s;
        const auto box=[&](const cv::Rect& b) {s<<'['<<b.x<<','<<b.y<<','<<b.width<<','<<b.height<<']';};
        s<<"{\"stage\":"<<static_cast<int>(f.phase)<<",\"phase\":\""<<vision::board_debug_phase_name(f.phase)
         <<"\",\"reason\":\""<<f.reason<<"\",\"id\":"<<f.base.id<<",\"target_id\":"<<f.target_id<<",\"observed\":"<<f.base.observed
         <<",\"confirmed\":"<<f.base.confirmed<<",\"box\":";box(f.base.current.box);
        s<<",\"clipped\":";box(f.clipped);
        s<<",\"edge_evidence\":"<<f.edge_evidence<<",\"road_centered\":"<<f.road_centered
         <<",\"near_center\":"<<f.near_center<<",\"far_center\":"<<f.far_center<<'}';
        const auto text=s.str();if(text.size()>=static_cast<std::size_t>(capacity))return 0;
        std::memcpy(info,text.c_str(),text.size()+1);return 1;
    }catch(...) {return 0;}
}
}
