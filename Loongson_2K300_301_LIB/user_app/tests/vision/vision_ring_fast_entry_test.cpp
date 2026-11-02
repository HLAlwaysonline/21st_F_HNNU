#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <fstream>
#include <iostream>

namespace {
cv::Mat load(const char* path,unsigned n) {
    std::ifstream in(path,std::ios::binary);assert(in);
    cv::Mat image(120,160,CV_8UC1);in.seekg((n-1)*19200);
    in.read(reinterpret_cast<char*>(image.data),19200);assert(in);
    image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);return image;
}
vision::RingPatchFrame update(vision::RingPatchMachine& machine,const cv::Mat& image,unsigned time) {
    const auto start=vision::find_start_line(image,27,6);
    vision::BorderTrace left,right;vision::trace_borders(image,start,left,right,25);
    return machine.update(image,start,left,right,time,25);
}
}
int main(int argc,char** argv) {
    using namespace vision;assert(argc==2);
    std::vector<cv::Point2f> corners;
    for(const auto& p:board::kGroundImageCorners)corners.emplace_back(p[0],p[1]);
    const auto H=make_ground_homography(corners,board::kGroundWidthMm,board::kGroundLengthMm,{160,120});
    const auto inverse=H.inv();
    for(bool mirror:{false,true}) {
        MainPathProcessor main;RingDebugProcessor debug;
        for(unsigned n=1;n<=105;++n) {
            auto image=load(argv[1],n);if(mirror)cv::flip(image,image,1);
            const auto time=1+std::llround((n-1)*1000./9.77);
            const auto m=main.update(image,camera_debug_config(),H,inverse,n,time,25);
            const auto d=debug.update(image,camera_debug_config(),{},H,inverse,n,time,25);
            if(n==99 || n==100 || n==102)for(const auto* r:{&m.ring,&d.result}) {
                assert(r->ring.status.side==(mirror?RingSide::Right:RingSide::Left));
                const auto expected=n==99?RingPatchStage::Discover:
                    n==100?RingPatchStage::FirstSeen:RingPatchStage::InitialEntry;
                assert(r->ring.status.stage==expected);
                assert(r->guidance.result.valid && r->guidance.result.target_found);
                if(n==99)assert(r->ring.features.a.y<65 && r->ring.features.p.x<0 && r->ring.patch.points.empty());
                if(n==100)assert(r->ring.features.a.y>=65 && r->ring.features.p.x>=0 && r->ring.patch.reason==RingPatchReason::Ready);
                if(n==102)assert(r->selected_route==(mirror?RingRoute::Right:RingRoute::Left));
            }
        }
    }
    // 远处持续可靠也不能提前补AP；近处仍需当前实测P，不发布远处候选坐标。
    const auto far=load(argv[1],99),near=load(argv[1],100),ordinary=load(argv[1],80);
    RingPatchMachine continuous;assert(continuous.start(RingSide::Left));
    for(unsigned t=1;t<=121;t+=10) {
        const auto f=update(continuous,far,t);
        assert(f.status.stage==RingPatchStage::Discover && f.features.p.x<0 && f.patch.points.empty());
    }
    assert(update(continuous,near,131).status.stage==RingPatchStage::FirstSeen);
    // 证据中断必须清零确认；不能借中断前时间或静止旧坐标跳阶段。
    RingPatchMachine interrupted;assert(interrupted.start(RingSide::Left));
    update(interrupted,far,1);update(interrupted,far,41);update(interrupted,ordinary,51);
    assert(update(interrupted,near,61).status.stage==RingPatchStage::Discover);
    assert(update(interrupted,near,131).status.stage==RingPatchStage::Discover);
    assert(update(interrupted,near,142).status.stage==RingPatchStage::FirstSeen);
    std::cout<<"PASS fast sampled left/right entry: confirmed approach, current near P, no early patch, interrupted evidence resets\n";
}
