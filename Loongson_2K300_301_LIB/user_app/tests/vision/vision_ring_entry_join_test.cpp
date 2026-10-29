#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor;
    unsigned joined=0,entry_valid=0,exit_valid=0,inside_valid=0;
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto saved=image.clone();
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,
            1+std::llround((n-1)*1000./30),25);
        const auto stage=f.result.ring.status.stage;
        if(stage==RingPatchStage::InitialEntry) {
            assert(f.result.selected_boundary==RingSide::Right);
            assert(f.result.guidance.center==f.result.candidate_right.center);
            entry_valid+=f.result.guidance.result.valid;
        }
        if(stage==RingPatchStage::Inside) inside_valid+=f.result.guidance.result.valid;
        if(stage==RingPatchStage::InnerExit) assert(f.result.selected_boundary==RingSide::Left);
        if(stage==RingPatchStage::Leaving) {
            assert(f.result.selected_boundary==RingSide::Right);
            assert(f.result.guidance.center==f.result.candidate_right.center);
            exit_valid+=f.result.guidance.result.valid;
        }
        if(n==353 || n==410) {
            assert(f.result.guidance.result.valid && f.result.guidance.result.target_y==55);
            const auto x=f.result.guidance.result.center_x2*.5f;
            if(n==353) assert(x<55); // 出口早期实测路线向左。
            else assert(x>=75 && x<=86); // 同一右边界在后期自然回正。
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
        assert(ring.status.stage==RingPatchStage::InitialEntry && ring.outer_trace.points.size()>60);
        if(path.center.empty() || !path.result.valid)
            std::cerr<<"F"<<n<<" must continue into measured outer-ring center; reason="<<path.reason
                <<" points="<<path.center.size()<<'\n';
        assert(!path.center.empty() && path.result.valid && path.result.target_found);
        assert(path.center.back().x<ring.features.entry_v.x-20 && path.center.back().y<=55);
        const auto target=sample_ring_arc_target(image,path.center,H,100.0f);
        assert(target.reason==RingArcReason::Ready);
        assert(path.result.center_x2==cvRound(target.point.x*2) && path.result.target_y==cvRound(target.point.y));
        assert(f.result.selected_boundary==RingSide::Right);
        assert(path.center==f.result.candidate_right.center);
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
    assert(joined==3 && entry_valid==42 && inside_valid==73 && exit_valid>=65);
    std::cout<<"PASS: 456 frames; stage3 continuous outer-ring 100mm; stage6 measured right leads left then straight; black/Unknown rejected\n";
}
