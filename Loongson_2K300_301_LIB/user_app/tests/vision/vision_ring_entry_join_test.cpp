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
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor;
    unsigned joined=0,entry_valid=0,exit_valid=0,inside_valid=0;
    bool exit_seen=false;
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto saved=image.clone();
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,
            1+std::llround((n-1)*1000./30),25);
        const auto stage=f.result.ring.status.stage;
        if(stage==RingPatchStage::InitialEntry || stage==RingPatchStage::InnerExit) {
            assert(f.result.selected_route==RingRoute::Left);
            assert(f.result.guidance.center==f.result.candidate_left.center);
            assert(f.result.candidate_right.center.empty());
        }
        if(stage==RingPatchStage::InitialEntry) {
            const bool reacquired=std::string(f.result.selection_reason)=="LEFT_OUTER_REACQUIRED";
            assert(f.result.selected_boundary==(reacquired?RingSide::Right:RingSide::Left));
            assert(reacquired || f.result.ring.outer_trace.points.empty());
            entry_valid+=f.result.guidance.result.valid;
        }
        if(stage==RingPatchStage::Inside) inside_valid+=f.result.guidance.result.valid;
        if(stage==RingPatchStage::InnerExit) assert(f.result.selected_boundary==
            ((std::string(f.result.selection_reason)=="INNER_EXIT_PATCH" ||
              std::string(f.result.selection_reason)=="INNER_EXIT_VISIBLE_PATCH")?RingSide::Right:RingSide::Left));
        if(stage==RingPatchStage::FirstSeen || stage==RingPatchStage::Leaving) {
            if(stage==RingPatchStage::Leaving)exit_seen=exit_seen || f.result.ring.features.outer_v.x>=0;
            const bool straight=stage==RingPatchStage::FirstSeen || exit_seen;
            assert(f.result.selected_route==(straight?RingRoute::Straight:RingRoute::Left));
            assert(f.result.selected_boundary==(straight?RingSide::Right:RingSide::Left));
            assert(f.result.guidance.center==(straight?f.result.candidate_right.center:f.result.candidate_left.center));
            assert((straight?f.result.candidate_left.center:f.result.candidate_right.center).empty());
            if(stage==RingPatchStage::Leaving)exit_valid+=f.result.guidance.result.valid;
        }
        if(n==101 || n==339 || n==353 || n==391 || n==410) {
            const bool leaving=n!=101 && n!=339;
            assert(f.result.selected_route==(leaving?RingRoute::Straight:RingRoute::Left));
            assert(f.result.selected_boundary==(leaving?RingSide::Right:RingSide::Left));
            assert(f.result.guidance.result.valid);
            if(f.result.guidance.result.valid) {
                assert(f.result.guidance.result.target_y>=55 && f.result.guidance.result.target_y<=80);
                assert(f.result.guidance.result.source==(leaving?PathSource::RightNormal:PathSource::LeftNormal));
            }
            const auto x=f.result.guidance.result.center_x2*.5f;
            if(n==101)assert(x<80 && f.result.guidance.center.back().x<20); // 入口选择整段向左分支。
            else if(n==391)assert(f.result.guidance.result.target_y==55 && x>=65 && x<=85);
            else if(n==410)assert(x>=65 && x<=95);
        }
        if(n==124) {
            for(int value:{kRoadBlack,kRoadInvalid}) {
                auto broken=image.clone();broken.row(83).setTo(value);
                const auto before=broken.clone();auto copy=processor;
                const auto bad=copy.update(broken,camera_debug_config(),{},H,inverse,n+1,
                    1+std::llround(n*1000./30),25);
                assert(!bad.result.guidance.result.valid); // 黑/未知断段不能靠另一候选绕过。
                assert(cv::norm(broken,before,cv::NORM_INF)==0);
            }
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        if(n!=124 && n!=135 && n!=141)continue;
        const auto& ring=f.result.ring;const auto& path=f.result.guidance;
        assert(ring.status.stage==RingPatchStage::InitialEntry && ring.outer_trace.points.empty());
        if(path.center.empty() || !path.result.valid)
            std::cerr<<"F"<<n<<" must preserve the measured left-branch center; reason="<<path.reason
                <<" points="<<path.center.size()<<'\n';
        assert(!path.center.empty() && path.result.valid && path.result.target_found);
        assert(path.center.back().x<ring.features.entry_v.x-20 && path.center.back().y<=80);
        int target_y=81;
        cv::Point2f expected(-1,-1);
        for(auto p:path.center)if(cvRound(p.y)>=55 && cvRound(p.y)<target_y) {
            target_y=cvRound(p.y);expected=p;
        }
        assert(target_y<=80 && path.result.center_x2==cvRound(expected.x*2) && path.result.target_y==target_y);
        assert(f.result.selected_boundary==RingSide::Left);
        assert(path.center==f.result.candidate_left.center);
        for(std::size_t i=0;i<path.center.size();++i) {
            const auto p=path.center[i];assert(std::isfinite(p.x) && std::isfinite(p.y));
            for(int dx=-1;dx<=1;++dx) {
                const int x=cvRound(p.x)+dx,y=cvRound(p.y);
                assert(road_pixel_at(image,x,y)==kRoadWhite && !vehicle_occluded(x,y,image.size()));
            }
            if(i)assert(cv::norm(p-path.center[i-1])<=1.5); // 拼接处没有跳点/断段。
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);++joined;
    }
    assert(joined==3 && entry_valid==109 && inside_valid==73 && exit_valid>=65);
    std::cout<<"PASS: 456 frames; continuous left entry, dynamic 55..80 target; stage6 selects straight exit; black/Unknown rejected\n";
}
