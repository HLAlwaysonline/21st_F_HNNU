// PC-only bridge to the car's actual C++ vision modules. No motor/network code.
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cstring>

namespace {
struct Engine {
    vision::RingDebugProcessor processor;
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
    return vision::ring_tuning_parameter(e.tuning,key,maximum);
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
    return vision::set_ring_tuning_parameter(static_cast<Engine*>(handle)->tuning,key,value);
}
int rd_scan(void* handle,int bottom,int width,int shift) noexcept {
    if(!handle || bottom<0 || bottom>64 || width<1 || width>160 || shift<1 || shift>160) return 0;
    auto& e=*static_cast<Engine*>(handle);
    e.config.bottom_skip=bottom;e.config.min_width=width;e.config.max_shift=shift;return 1;
}
void rd_reset(void* handle) noexcept {
    if(handle) {auto& e=*static_cast<Engine*>(handle);e.processor.reset();e.frame=0;}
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
        // Offline video may inspect both routes; the board computes only its selected route.
        const auto result=e.processor.update(image,config,e.tuning,e.H,e.inverse,++e.frame,timestamp,25,true);
        cv::Mat overlay(120,160,CV_8UC3,output);cv::cvtColor(image,overlay,cv::COLOR_GRAY2BGR);
        draw_ring_debug(overlay,result);
        const auto text=ring_debug_json(result,false);
        if(text.size()>=static_cast<std::size_t>(capacity)) return 0;
        std::memcpy(info,text.c_str(),text.size()+1);return 1;
    } catch(...) {return 0;}
}
}
