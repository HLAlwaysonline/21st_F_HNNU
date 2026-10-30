#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==2);std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor;
    cv::Mat waiting;bool seen=false;unsigned turns=0,straight=0;
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto saved=image.clone();
        const auto time=1+std::llround((n-1)*1000./30);
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,time,25);
        const auto& r=f.result;const auto& path=r.guidance;
        if(n==340) {
            waiting=image.clone();
            if(r.selected_route!=RingRoute::Left)std::cerr<<"F340 exits too early: "<<r.selection_reason<<'\n';
            assert(r.ring.status.stage==RingPatchStage::Leaving && r.ring.features.outer_v.x<0);
            assert(r.selected_route==RingRoute::Left && r.selected_boundary==RingSide::Left);
            assert(path.result.valid && path.result.target_found && path.result.center_x2<160);
            assert(path.center.back().x<path.center.front().x);
        }
        if(r.ring.status.stage==RingPatchStage::Leaving) {
            seen=seen || r.ring.features.outer_v.x>=0;
            assert(r.selected_route==(seen?RingRoute::Straight:RingRoute::Left));
            assert(r.selected_boundary==(seen?RingSide::Right:RingSide::Left));
            assert(path.center==(seen?r.candidate_right.center:r.candidate_left.center));
            if(!seen) {
                if(!path.result.valid)std::cerr<<"left exit turn lost at F"<<n<<": "<<f.reason<<'\n';
                assert(path.result.valid && path.result.target_found);
            }
            if(seen)++straight;else ++turns;
        }
        if(n==353 || n==391)assert(r.selected_route==RingRoute::Straight && path.result.valid);
        if(n==345) {
            assert(std::string(r.selection_reason)=="EXIT_TURN_LEFT_VISIBLE");
            for(int value:{kRoadBlack,kRoadInvalid}) {
                auto blocked=image.clone();blocked.row(82).setTo(value);auto trial=processor;
                const auto bad=trial.update(blocked,camera_debug_config(),{},H,inverse,n+1,time+34,25);
                assert(!bad.result.guidance.result.valid); // 不能借画框越过真正的断路。
            }
        }
        if(n==391) {
            assert(path.result.target_y==55 && path.result.center_x2>=130 && path.result.center_x2<=170);
            // 已确认直行后，即使V短暂消失或长断流，也不能重新选择环内左分支。
            for(unsigned delay:{34,700}) {
                auto trial=processor;
                const auto missing=trial.update(waiting,camera_debug_config(),{},H,inverse,n+1,time+delay,25);
                assert(missing.result.ring.features.outer_v.x<0);
                assert(missing.result.selected_route==RingRoute::Straight);
                assert(missing.result.selected_boundary==RingSide::Right);
                // 已选直行后，V短失不否决本帧真实右边界中线，也不返回左支路。
                if(missing.result.guidance.result.valid)
                    assert(missing.result.guidance.result.source==PathSource::RightNormal);
            }
        }
        for(std::size_t i=0;i<path.center.size();++i) {
            if(r.ring.status.stage!=RingPatchStage::Leaving)break;
            const auto p=path.center[i];
            for(int dx=-1;dx<=1;++dx)assert(road_pixel_at(image,cvRound(p.x)+dx,cvRound(p.y))==kRoadWhite);
            if(i)assert(cv::norm(p-path.center[i-1])<=1.5);
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
    }
    assert(turns==16 && straight==68);
    std::cout<<"PASS: stage6 turns left before current exit V, commits straight once seen; F340 left/F391 straight; no return on loss/gap\n";
}
