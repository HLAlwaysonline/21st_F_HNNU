#include "vision_ring_debug.hpp"
#include <fstream>
#include <cassert>
#include <iostream>
#include <cmath>
#include <string>

int main(int argc,char** argv) {
    using namespace vision;
    static_assert(static_cast<unsigned>(RingPatchStage::FirstSeen)==2,"AP continuity is stage 2");
    assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    RingDebugProcessor processor;auto config=camera_debug_config();config.lookahead=37;
    unsigned frames=0,discovery=0,first=0,with_points=0,with_patch=0,valid=0,held=0;
    unsigned first_frame=0,last_frame=0;
    for(unsigned n=1;;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);if(!input)break;
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto saved=image.clone();
        const auto frame=processor.update(image,config,{},H,inverse,n,1+std::llround((n-1)*1000./30),25);
        const auto& ring=frame.result.ring;const auto& path=frame.result.guidance;
        assert(cv::norm(image,saved,cv::NORM_INF)==0);++frames;
        if(n==49)assert(ring.status.stage==RingPatchStage::FirstSeen && !path.center.empty());
        if(n==54)assert(ring.status.stage==RingPatchStage::InitialEntry);
        if(ring.status.stage==RingPatchStage::Discover) {
            ++discovery;assert(ring.patch.points.empty());
        }
        if(ring.status.stage!=RingPatchStage::FirstSeen)continue;
        if(first_frame==0)first_frame=n;
        if(last_frame)assert(n==last_frame+1);
        last_frame=n;
        ++first;held+=ring.features.a_held;
        if(ring.features.a.x>=0 && ring.features.p.x>=0) {
            ++with_points;
            // 有当前P和本次A时，有限虚拟补边不能因其所在像素是黑色而消失。
            if(ring.reason!=RingFrameReason::Ready || ring.patch.points.empty())
                std::cerr<<"frame="<<n<<" reason="<<static_cast<unsigned>(ring.reason)<<" A="<<ring.features.a<<" P="<<ring.features.p<<'\n';
            assert(ring.reason==RingFrameReason::Ready && !ring.patch.points.empty());++with_patch;
        }
        for(auto p:path.center) {
            const cv::Point q(cvRound(p.x),cvRound(p.y));
            assert(q.y>=25 && q.y<=92 && !vehicle_occluded(q.x,q.y,image.size()));
            assert(road_pixel_at(image,q.x,q.y)==kRoadWhite);
        }
        if(path.result.valid) {
            ++valid;
            assert(path.result.target_found && frame.result.selected_route==RingRoute::Straight);
            assert(path.result.source==PathSource::RightNormal);
            assert(frame.result.candidate_left.center.empty() && ring.outer_trace.points.empty());
            const auto a=ring.patch.points.front(),b=ring.patch.points.back();
            for(auto p:path.center) if(p.y>=b.y && p.y<=a.y)
                assert((p.x-1-a.x)*(a.y-b.y)>(b.x-a.x)*(a.y-p.y));
            int target_y=81;
            cv::Point2f expected(-1,-1);
            for(auto p:path.center)if(cvRound(p.y)>=55 && cvRound(p.y)<target_y) {
                target_y=cvRound(p.y);expected=p;
            }
            assert(target_y<=80 && path.result.target_y==target_y);
            assert(path.result.center_x2==cvRound(expected.x*2));
            const int target_x=cvRound(path.result.center_x2*.5f);
            for(int dx=-1;dx<=1;++dx) {
                assert(road_pixel_at(image,target_x+dx,target_y)==kRoadWhite);
                assert(!vehicle_occluded(target_x+dx,target_y,image.size()));
            }
        }
    }
    assert(frames==456 && discovery>0 && first>0 && held>0 && with_patch==with_points && with_points==first);
    std::cout<<"PASS: discovery="<<discovery<<" stage2="<<first<<" frames="<<first_frame<<".."<<last_frame
        <<" current AP="<<with_points<<" patch="<<with_patch<<" target="<<valid<<'\n';
    RingPatchFeatures p;p.a={38,84};p.p={42,84};
    const StartLine seed{true,92,0,130};
    const auto horizontal=make_ring_patch({RingPatchStage::FirstSeen,RingSide::Left},p,seed,{160,120},25);
    assert(horizontal.reason==RingPatchReason::Ready && horizontal.points.size()==5);
}
