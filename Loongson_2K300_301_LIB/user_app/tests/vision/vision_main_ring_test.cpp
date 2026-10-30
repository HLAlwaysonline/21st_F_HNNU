#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
using namespace vision;
struct Ordinary {
    CrossTracker cross;GuidancePredictor predictor;AdaptiveLookahead lookahead;
    GuidancePath update(const cv::Mat& image,const DebugConfig& config,const cv::Mat& H,
        const cv::Mat& inverse,unsigned n,std::uint64_t t) {
        const auto start=find_start_line(image,config.bottom_skip,config.min_width);BorderTrace l,r;
        trace_borders(image,start,l,r,25);const auto lp=process_border(l,image.size()),rp=process_border(r,image.size());
        const auto lc=find_corner_candidates(calculate_border_turns(lp),true),rc=find_corner_candidates(calculate_border_turns(rp),false);
        const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
        const auto observed=make_road_trace(l,r,lp,rp,start,image.cols,config,25);CrossStraightPath f;
        auto path=lookahead.select(image,start,observed,cross,f,{l,lp,lc,lt},{r,rp,rc,rt},H,inverse,config,n,t,25);
        auto selected=config;
        if(path.result.target_y>=25 && path.result.target_y<=start.y)selected.lookahead=start.y-path.result.target_y;
        predictor.update(image,start,f,selected,path,25);return path;
    }
};
void same(const GuidancePath& a,const GuidancePath& b) {
    assert(a.center==b.center && a.result.valid==b.result.valid && a.result.target_found==b.result.target_found);
    assert(a.result.target_y==b.result.target_y && a.result.center_x2==b.result.center_x2);
    assert(a.result.source==b.result.source && a.result.deviation_x2==b.result.deviation_x2);
}
}
int main(int argc,char** argv) {
    using namespace vision;assert(argc==3);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));const auto config=camera_debug_config();
    std::ifstream raw(argv[1],std::ios::binary);assert(raw);MainPathProcessor main,right_only;RingDebugProcessor debug;
    RingDebugProcessor right_debug;unsigned counts[7]={};
    for(unsigned n=1;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto saved=image.clone();
        const auto t=1+std::llround((n-1)*1000./30);
        const auto f=main.update(image,config,H,inverse,n,t,25);
        const auto d=debug.update(image,config,{},H,inverse,n,t,25);
        const unsigned stage=unsigned(f.ring.ring.status.stage);++counts[stage];
        assert(stage==unsigned(d.result.ring.status.stage));
        assert(!f.ring.guidance.result.ring_debug); // 主程序环岛输出不带调试窗口所有权。
        if(f.ring.active()) {
            assert(f.ring.ring.status.side==RingSide::Left);same(f.ring.guidance,d.result.guidance);
            assert(f.cross.phase==CrossPhase::Normal && f.ring.guidance.result.source!=PathSource::TrendPrediction);
            if(stage!=4)assert(f.left_path.empty() && f.right_path.empty()); // 跳过普通双边处理。
        } else if(f.ring.guidance.result.valid)assert(f.ring.guidance.result.target_y>=45 && f.ring.guidance.result.target_y<=61);
        cv::Mat mirrored;cv::flip(image,mirrored,1);
        const auto r=right_only.update(mirrored,config,H,inverse,n,t,25);
        const auto rd=right_debug.update(mirrored,config,{},H,inverse,n,t,25);
        assert(unsigned(r.ring.ring.status.stage)==stage);
        if(r.ring.active()) {
            assert(r.ring.ring.status.side==RingSide::Right);same(r.ring.guidance,rd.result.guidance);
        }
        assert(cv::norm(saved,image,cv::NORM_INF)==0);
    }
    for(unsigned stage=1;stage<=6;++stage)assert(counts[stage]>0);
    MainPathProcessor negative,negative_mirror;Ordinary ordinary,ordinary_mirror;
    std::ifstream cross(argv[2],std::ios::binary);assert(cross);
    for(unsigned n=1;n<=162;++n) {
        cv::Mat image(120,160,CV_8UC1);cross.read(reinterpret_cast<char*>(image.data),19200);assert(cross);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto t=1+std::llround((n-1)*1000./30);
        const auto f=negative.update(image,config,H,inverse,n,t,25);assert(!f.ring.active());
        same(f.ring.guidance,ordinary.update(image,config,H,inverse,n,t));
        cv::Mat mirrored;cv::flip(image,mirrored,1);
        const auto r=negative_mirror.update(mirrored,config,H,inverse,n,t,25);assert(!r.ring.active());
        same(r.ring.guidance,ordinary_mirror.update(mirrored,config,H,inverse,n,t));
    }
    std::cout<<"PASS actual main processor: left/right rings match debug; no debug ownership; single border scan; 162 cross outputs unchanged\n";
}
