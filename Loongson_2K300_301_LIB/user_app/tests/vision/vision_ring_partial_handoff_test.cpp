#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <cassert>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace vision;
    assert(argc==2);
    std::ifstream raw(argv[1],std::ios::binary);assert(raw);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    MainPathProcessor main;RingDebugProcessor debug,unknown,held;
    cv::Mat image(120,160,CV_8UC1);
    unsigned number=0;bool patched=false,entered=false;
    while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
        ++number;image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto time=1+std::llround((number-1)*1000./9.78);
        const auto m=main.update(image,camera_debug_config(),H,inverse,number,time,25);
        const auto d=debug.update(image,camera_debug_config(),{},H,inverse,number,time,25);
        auto obstructed=image;
        if(number==83) {obstructed=image.clone();obstructed.row(80).setTo(125);}
        const auto blocked=unknown.update(obstructed,camera_debug_config(),{},H,inverse,number,time,25);
        if(number==83)assert(!blocked.result.guidance.result.valid);
        if(number<=66) {
            held.update(image,camera_debug_config(),{},H,inverse,number,time,25);
            if(number==66)for(unsigned i=1;i<=20;++i) {
                const auto still=held.update(image,camera_debug_config(),{},H,inverse,number+i,time+i*11,25);
                assert(still.result.ring.status.stage==RingPatchStage::FirstSeen);
                assert(still.result.ring.features.p.x>=0);
                assert(still.result.ring.patch.reason==RingPatchReason::Ready);
                assert(still.result.guidance.result.valid);
            }
        }
        if(number==65) {
            // 单纯手动指定右环不能放宽黑岛检查，须先有自动游程确认。
            const auto start=find_start_line(image,27,6);
            BorderTrace left,right;trace_borders(image,start,left,right,25);
            RingPatchMachine manual;assert(manual.start(RingSide::Right));
            for(unsigned t=1;t<=221;t+=11)
                assert(manual.update(image,start,left,right,t,25).status.stage==RingPatchStage::Discover);
        }
        if(number==66 || number==67) {
            for(const auto* result:{&m.ring,&d.result}) {
                assert(result->ring.status.side==RingSide::Right);
                assert(result->ring.status.stage==RingPatchStage::FirstSeen);
                assert(result->ring.features.a.y>=65 && !result->ring.features.a_held);
                assert(result->ring.features.p.x>=0 && result->ring.features.p.y<result->ring.features.a.y);
                assert(result->ring.patch.reason==RingPatchReason::Ready);
                assert(result->selected_boundary==RingSide::Left);
                assert(result->guidance.result.valid);
            }
            assert(m.ring.ring.features.p==d.result.ring.features.p);
            assert(m.ring.guidance.center==d.result.guidance.center);patched=true;
        }
        if(number==69) {
            assert(m.ring.ring.status.stage==RingPatchStage::InitialEntry);
            assert(d.result.ring.status.stage==RingPatchStage::InitialEntry);entered=true;
        }
        if(number==83 || number==85 || number==86) {
            for(const auto* result:{&m.ring,&d.result}) {
                assert(result->ring.status.stage==RingPatchStage::InitialEntry);
                assert(result->selected_route==RingRoute::Right);
                assert(result->guidance.result.valid && result->guidance.result.target_found);
                assert(result->guidance.result.target_y>=55 && result->guidance.result.target_y<=80);
                assert(result->guidance.result.center_x2>m.start.left_x+m.start.right_x);
                const auto& center=result->guidance.center;
                assert(!center.empty());
                for(std::size_t i=0;i<center.size();++i) {
                    const cv::Point p(cvRound(center[i].x),cvRound(center[i].y));
                    for(int dx=-1;dx<=1;++dx)assert(road_pixel_at(image,p.x+dx,p.y)==kRoadWhite);
                    if(i)assert(std::abs(center[i].x-center[i-1].x)<=1 &&
                        std::abs(center[i].y-center[i-1].y)<=1);
                }
            }
        }
    }
    assert(number==93 && patched && entered);
    std::cout<<"PASS confirmed partial right island: current near A/P, finite patch and entry; main/debug\n";
}
