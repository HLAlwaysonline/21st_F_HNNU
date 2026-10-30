#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
cv::Point reflected(cv::Point p) {return p.x<0?p:cv::Point(159-p.x,p.y);}
void checked(const cv::Mat& image,const vision::GuidancePath& path) {
    for(std::size_t i=0;i<path.center.size();++i) {
        const auto p=path.center[i];
        for(int dx=-1;dx<=1;++dx)assert(vision::road_pixel_at(image,cvRound(p.x)+dx,cvRound(p.y))==vision::kRoadWhite);
        if(i)assert(cv::norm(p-path.center[i-1])<=1.5);
    }
}
}
int main(int argc,char** argv) {
    using namespace vision;assert(argc==2);std::ifstream raw(argv[1],std::ios::binary);assert(raw);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor l,r;MainPathProcessor main;
    unsigned counts[7]={},valid[7]={};
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);cv::Mat mirror;cv::flip(image,mirror,1);
        const auto saved=mirror.clone();const auto time=1+std::llround((n-1)*1000./30);
        const auto left=l.update(image,camera_debug_config(),{},H,inverse,n,time,25);
        const auto right=r.update(mirror,camera_debug_config(),{},H,inverse,n,time,25);
        const auto m=main.update(mirror,camera_debug_config(),H,inverse,n,time,25);
        const unsigned stage=unsigned(left.result.ring.status.stage),actual=unsigned(right.result.ring.status.stage);
        if(actual!=stage)std::cerr<<"F"<<n<<" left stage="<<stage<<" right stage="<<actual<<'\n';
        assert(actual==stage && unsigned(m.ring.ring.status.stage)==stage);
        if(stage) {
            ++counts[stage];valid[stage]+=right.result.guidance.result.valid;
            assert(right.result.ring.status.side==RingSide::Right);
            const auto& a=left.result.ring.features;const auto& b=right.result.ring.features;
            assert(b.a==reflected(a.a) && b.p==reflected(a.p) && b.entry_v==reflected(a.entry_v));
            assert(b.inner_v==reflected(a.inner_v) && b.outer_v==reflected(a.outer_v));
            assert(m.ring.guidance.center==right.result.guidance.center);
            assert(m.ring.guidance.result.valid==right.result.guidance.result.valid && !m.ring.guidance.result.ring_debug);
            if(left.result.selected_boundary!=RingSide::None)
                assert(right.result.selected_boundary==(left.result.selected_boundary==RingSide::Left?RingSide::Right:RingSide::Left));
            if(left.result.selected_route==RingRoute::Left)assert(unsigned(right.result.selected_route)==3);
            if(left.result.selected_route==RingRoute::Straight)assert(right.result.selected_route==RingRoute::Straight);
            if(stage!=4)checked(mirror,right.result.guidance);
        }
        assert(cv::norm(saved,mirror,cv::NORM_INF)==0);
    }
    for(unsigned stage=1;stage<=6;++stage) {
        std::cout<<"stage "<<stage<<": "<<valid[stage]<<'/'<<counts[stage]<<" valid\n";
        assert(counts[stage]>0 && valid[stage]==counts[stage]);
    }
    std::cout<<"PASS right six-stage mirror: features, route/boundary, actual main/debug, immutable current pixels\n";
}
