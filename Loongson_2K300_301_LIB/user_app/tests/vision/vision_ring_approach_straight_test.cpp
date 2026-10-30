#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    std::vector<cv::Mat> images;
    for(unsigned n=0;n<456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);images.push_back(image);
    }
    // 当前A仍可见时，即使V已出现、旧P距离参数已满足，也不能准备左转。
    RingPatchMachine visible;assert(visible.start(RingSide::Left));
    assert(visible.advance(RingPatchStage::FirstSeen));
    // 平移真实像素15行：A仍在80行，V已到旧放行阈值46行；不放宽任何调参。
    cv::Mat visible_scene(120,160,CV_8UC1,cv::Scalar(0));
    images[28].rowRange(25,78).copyTo(visible_scene.rowRange(40,93));
    bool saw_v=false;
    const auto start=find_start_line(visible_scene,27,6);BorderTrace l,r;
    trace_borders(visible_scene,start,l,r,25);
    for(unsigned time:{1u,33u,65u,97u,129u,161u}) {
        const auto f=visible.update(visible_scene,start,l,r,time,25);
        saw_v=saw_v || f.features.entry_v.x>=0;
        if(f.status.stage!=RingPatchStage::FirstSeen)std::cerr<<"visible A entered stage3\n";
        assert(f.status.stage==RingPatchStage::FirstSeen && !f.features.a_held);
    }
    assert(saw_v);
    auto missing_a=visible_scene.clone();missing_a(cv::Rect(0,40,60,53)).setTo(255);
    const auto missing_start=find_start_line(missing_a,27,6);BorderTrace ml,mr;
    trace_borders(missing_a,missing_start,ml,mr,25);
    const auto missing=visible.update(missing_a,missing_start,ml,mr,193,25);
    assert(missing.status.stage==RingPatchStage::FirstSeen && missing.features.a_held);
    const auto restored=visible.update(visible_scene,start,l,r,225,25);
    assert(restored.status.stage==RingPatchStage::FirstSeen && !restored.features.a_held);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor single,dual;
    unsigned approaches=0,entries=0;bool entered=false;
    for(unsigned i=0;i<images.size();++i) {
        const auto saved=images[i].clone();const auto time=1+std::llround(i*1000./30);
        const auto f=single.update(images[i],camera_debug_config(),{},H,inverse,i+1,time,25);
        const auto d=dual.update(images[i],camera_debug_config(),{},H,inverse,i+1,time,25,true);
        const auto& out=f.result;const auto& path=out.guidance;
        assert(out.ring.status.stage==d.result.ring.status.stage && out.selected_route==d.result.selected_route);
        assert(path.center==d.result.guidance.center && path.result.valid==d.result.guidance.result.valid);
        assert(path.result.center_x2==d.result.guidance.result.center_x2 && path.result.target_y==d.result.guidance.result.target_y);
        assert(std::string(out.selection_reason)==d.result.selection_reason);
        if(out.ring.status.stage==RingPatchStage::FirstSeen) {
            ++approaches;assert(!entered);
            assert(out.selected_route==RingRoute::Straight && out.selected_boundary==RingSide::Right);
            assert(std::string(out.selection_reason)=="APPROACH_STRAIGHT");
            assert(out.candidate_left.center.empty() && out.ring.outer_trace.points.empty());
            assert(path.center==out.candidate_right.center);
            if(out.ring.patch.points.size()>1) {
                const auto a=out.ring.patch.points.front(),b=out.ring.patch.points.back();
                for(auto p:path.center) if(p.y>=b.y && p.y<=a.y) {
                    assert(a.y>b.y);
                    assert((p.x-1-a.x)*(a.y-b.y)>(b.x-a.x)*(a.y-p.y));
                }
            }
            if(path.result.valid)assert(path.result.source==PathSource::RightNormal);
        }
        if(out.ring.status.stage==RingPatchStage::InitialEntry) {
            ++entries;entered=true;assert(out.selected_route==RingRoute::Left);
        }
        assert(cv::norm(images[i],saved,cv::NORM_INF)==0);
    }
    assert(approaches>0 && entries>0);
    // 不同当前地面标定尺度让法线靠近AP，不能因仍为白区而穿越虚拟左边界。
    unsigned limit_samples=0;
    for(float width:{100.f,125.f,150.f}) {
        const auto testH=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
            {92.115f,74.235f},{64.70f,75.575f}},width,125,{160,120});
        cv::Mat testInverse;assert(cv::invert(testH,testInverse));RingDebugProcessor clipped;
        for(unsigned i=0;i<53;++i) {
            const auto f=clipped.update(images[i],camera_debug_config(),{},testH,testInverse,
                i+1,1+std::llround(i*1000./30),25);
            if(f.result.ring.status.stage!=RingPatchStage::FirstSeen)continue;
            const auto& patch=f.result.ring.patch;
            if(patch.points.size()<2)continue;
            const auto a=patch.points.front(),b=patch.points.back();
            for(auto p:f.result.guidance.center)if(p.y>=b.y && p.y<=a.y) {
                ++limit_samples;
                assert((p.x-1-a.x)*(a.y-b.y)>(b.x-a.x)*(a.y-p.y));
            }
        }
    }
    assert(limit_samples>0);
    std::cout<<"PASS: visible A blocks entry; stage2 straight/right of AP; stage3 left; single/dual identical\n";
}
