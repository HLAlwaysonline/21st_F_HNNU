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
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor,diagnostic;
    unsigned checked=0;
    bool exit_seen=false;
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto saved=image.clone();
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,1+std::llround((n-1)*1000./30),25);
        const auto d=diagnostic.update(image,camera_debug_config(),{},H,inverse,n,
            1+std::llround((n-1)*1000./30),25,true);
        const auto& selected=f.result.guidance;const auto& other=d.result.guidance;
        if(n>=367 && n<=369) {
            assert(selected.result.valid && selected.result.target_y==55);
            assert(selected.result.center_x2>=100 && selected.result.center_x2<=140);
        }
        if(n==391) {
            std::cerr<<"F391 exit target x="<<selected.result.center_x2*.5f
                <<" reason="<<f.result.selection_reason<<'\n';
            assert(selected.result.valid && selected.result.target_y==55 &&
                selected.result.center_x2>=130 && selected.result.center_x2<=170);
            assert(selected.result.source==PathSource::RightNormal);
            for(int value:{kRoadBlack,kRoadInvalid}) {
                auto broken=image.clone();broken.row(83).setTo(value);
                const auto before=broken.clone();auto copy=processor;
                const auto bad=copy.update(broken,camera_debug_config(),{},H,inverse,n+1,
                    1+std::llround(n*1000./30),25);
                assert(!bad.result.guidance.result.valid); // 选直行也不能越过黑/Unknown断段。
                assert(cv::norm(broken,before,cv::NORM_INF)==0);
            }
        }
        assert(f.result.ring.status.stage==d.result.ring.status.stage);
        assert(f.result.ring.status.side==d.result.ring.status.side);
        assert(f.result.ring.reason==d.result.ring.reason);
        assert(f.result.ring.features.a==d.result.ring.features.a && f.result.ring.features.p==d.result.ring.features.p);
        assert(f.result.ring.features.entry_v==d.result.ring.features.entry_v &&
            f.result.ring.features.inner_v==d.result.ring.features.inner_v &&
            f.result.ring.features.outer_v==d.result.ring.features.outer_v);
        assert(f.result.ring.patch.points==d.result.ring.patch.points);
        assert(f.result.ring.outer_trace.points==d.result.ring.outer_trace.points);
        assert(selected.center==other.center && selected.path_source==other.path_source);
        assert(selected.result.valid==other.result.valid && selected.result.target_found==other.result.target_found);
        assert(selected.result.frame==other.result.frame && selected.result.timestamp_ms==other.result.timestamp_ms);
        assert(selected.result.target_y==other.result.target_y && selected.result.center_x2==other.result.center_x2 &&
            selected.result.deviation_x2==other.result.deviation_x2 && selected.result.source==other.result.source);
        assert(f.result.selected_route==d.result.selected_route && f.result.selected_boundary==d.result.selected_boundary);
        assert(std::string(f.result.selection_reason)==d.result.selection_reason);
        if(f.result.ring.status.stage==RingPatchStage::Leaving) {
            exit_seen=exit_seen || f.result.ring.features.outer_v.x>=0;
            assert(f.result.selected_route==(exit_seen?RingRoute::Straight:RingRoute::Left));
            assert(f.result.selected_boundary==(exit_seen?RingSide::Right:RingSide::Left));
            assert(std::string(f.result.selection_reason)==(exit_seen?"EXIT_STRAIGHT":
                n>=345 && n<=347?"EXIT_TURN_LEFT_VISIBLE":"EXIT_TURN_LEFT"));
            assert(selected.center==(exit_seen?f.result.candidate_right.center:f.result.candidate_left.center));
            assert((exit_seen?f.result.candidate_left.center:f.result.candidate_right.center).empty());
        } else if(f.result.ring.status.stage==RingPatchStage::FirstSeen ||
            f.result.ring.status.stage==RingPatchStage::Discover) {
            assert(f.result.selected_route==RingRoute::Straight && f.result.selected_boundary==RingSide::Right);
            assert(selected.center==f.result.candidate_right.center && f.result.candidate_left.center.empty());
        } else assert(f.result.candidate_right.center.empty());
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        if(n!=101 && n!=339 && n!=391 && n!=410)continue;
        const auto& path=f.result.guidance;
        const bool leaving=n!=101 && n!=339;
        assert(f.result.selected_route==(leaving?RingRoute::Straight:RingRoute::Left));
        assert(f.result.selected_boundary==(leaving?RingSide::Right:RingSide::Left));
        assert(path.result.valid); // 出环V尚未出现的F339保持真实左向路线。
        if(path.result.valid) {
            assert(path.result.target_found && path.result.target_y>=55 && path.result.target_y<=80);
            assert(path.result.source==(leaving?PathSource::RightNormal:PathSource::LeftNormal));
        }
        assert(path.center==(leaving?f.result.candidate_right.center:f.result.candidate_left.center));
        assert((leaving?f.result.candidate_left.center:f.result.candidate_right.center).empty());
        for(std::size_t i=0;i<path.center.size();++i) {
            const auto q=path.center[i];
            for(int dx=-1;dx<=1;++dx)assert(road_pixel_at(image,cvRound(q.x)+dx,cvRound(q.y))==kRoadWhite &&
                !vehicle_occluded(cvRound(q.x)+dx,cvRound(q.y),image.size()));
            if(i)assert(cv::norm(q-path.center[i-1])<=1.5);
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);++checked;
    }
    assert(checked==4);
    std::cout<<"PASS: 456 frames single/dual outputs identical; F101 left; stage6 straight with current right reference; F391/F410 valid; dynamic target\n";
}
