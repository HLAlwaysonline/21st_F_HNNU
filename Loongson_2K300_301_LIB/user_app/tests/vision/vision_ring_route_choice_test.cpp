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
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor,diagnostic;
    unsigned checked=0;
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto saved=image.clone();
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,1+std::llround((n-1)*1000./30),25);
        const auto d=diagnostic.update(image,camera_debug_config(),{},H,inverse,n,
            1+std::llround((n-1)*1000./30),25,true);
        const auto& selected=f.result.guidance;const auto& other=d.result.guidance;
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
        assert(f.result.candidate_right.center.empty());
        if(n!=101 && n!=339 && n!=410)continue;
        const auto& path=f.result.guidance;
        if(f.result.selected_boundary!=RingSide::Left || !path.result.valid)
            std::cerr<<"F"<<n<<" expected left route and reachable dynamic target, selected="
                <<int(f.result.selected_boundary)<<" reason="<<path.reason<<'\n';
        assert(f.result.selected_boundary==RingSide::Left);
        assert(path.result.valid && path.result.target_found && path.result.target_y>=55 && path.result.target_y<=80);
        assert(path.result.source==PathSource::LeftNormal);
        assert(path.center==f.result.candidate_left.center);
        assert(f.result.candidate_right.center.empty()); // 主板不计算未选侧。
        if(n==339)assert(path.center.back().x<path.center.front().x);
        for(std::size_t i=0;i<path.center.size();++i) {
            const auto q=path.center[i];
            for(int dx=-1;dx<=1;++dx)assert(road_pixel_at(image,cvRound(q.x)+dx,cvRound(q.y))==kRoadWhite &&
                !vehicle_occluded(cvRound(q.x)+dx,cvRound(q.y),image.size()));
            if(i)assert(cv::norm(q-path.center[i-1])<=1.5);
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);++checked;
    }
    assert(checked==3);
    std::cout<<"PASS: 456 frames single/dual outputs identical; F101/F339 left; F410 current-V left recovery; dynamic target\n";
}
