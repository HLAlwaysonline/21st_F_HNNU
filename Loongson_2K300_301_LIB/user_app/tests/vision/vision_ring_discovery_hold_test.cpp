#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <cassert>
#include <fstream>
#include <iostream>

namespace {
using namespace vision;
cv::Mat load(const char* path,unsigned n) {
    std::ifstream in(path,std::ios::binary);assert(in);
    cv::Mat image(120,160,CV_8UC1);in.seekg((n-1)*19200);
    in.read(reinterpret_cast<char*>(image.data),19200);assert(in);
    image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);return image;
}
struct Replay {
    MainPathProcessor main;RingDebugProcessor debug;
    cv::Mat H,inverse;unsigned frame=0;
    Replay() {
        std::vector<cv::Point2f> corners;
        for(const auto& p:board::kGroundImageCorners)corners.emplace_back(p[0],p[1]);
        H=make_ground_homography(corners,board::kGroundWidthMm,board::kGroundLengthMm,{160,120});
        inverse=H.inv();
    }
    RingGuidanceFrame update(const cv::Mat& image,unsigned time,bool compare=true) {
        const auto m=main.update(image,camera_debug_config(),H,inverse,++frame,time,25);
        const auto d=debug.update(image,camera_debug_config(),{},H,inverse,frame,time,25);
        if(compare && m.ring.ring.status.stage!=d.result.ring.status.stage)
            std::cerr<<"frame="<<frame<<" time="<<time<<" main="<<int(m.ring.ring.status.stage)
                <<" debug="<<int(d.result.ring.status.stage)<<" main reason="<<m.ring.guidance.reason
                <<" debug reason="<<d.result.guidance.reason<<'\n';
        if(compare) {
            assert(m.ring.ring.status.stage==d.result.ring.status.stage);
            assert(m.ring.ring.status.side==d.result.ring.status.side);
        }
        if(compare && m.ring.active()) {
            assert(m.ring.guidance.result.valid==d.result.guidance.result.valid);
            assert(m.ring.guidance.center==d.result.guidance.center);
            assert(!m.ring.guidance.result.ring_debug);
        }
        return m.ring;
    }
};
void discovered(const RingGuidanceFrame& f) {
    assert(f.ring.status.stage==RingPatchStage::Discover && f.ring.status.side==RingSide::Right);
    assert(f.ring.features.p.x<0 && f.ring.patch.points.empty());
    assert(f.selected_boundary==RingSide::Left && f.selected_route==RingRoute::Straight);
}
cv::Mat interrupt(const cv::Mat& image,const RingGuidanceFrame& f,int y) {
    auto out=image.clone();bool found=false;
    for(auto p:f.guidance.center)if(cvRound(p.y)==y) {
        out.at<unsigned char>(y,cvRound(p.x))=0;found=true;break;
    }
    assert(found);return out;
}
}
int main(int argc,char** argv) {
    using namespace vision;assert(argc==4);
    const auto image=load(argv[1],21);
    Replay seed;RingGuidanceFrame f;
    for(unsigned i=0;i<13;++i)f=seed.update(image,1+11*i);
    discovered(f);assert(f.ring.discovery_by_runs && f.guidance.result.target_y==55);
    for(int y:{55,70}) {
        auto replay=seed;const auto cut=interrupt(image,f,y);
        const auto current=replay.update(cut,144);
        discovered(current);
        assert(current.guidance.result.valid && current.guidance.result.target_found);
        assert(current.guidance.result.target_y>55 && current.guidance.result.target_y<=80);
        for(auto p:current.guidance.center)for(int dx=-1;dx<=1;++dx)
            assert(road_pixel_at(cut,cvRound(p.x)+dx,cvRound(p.y))==kRoadWhite);
        const auto back=replay.update(image,155);discovered(back);
        assert(back.guidance.result.valid && back.guidance.result.target_y==55);
    }
    auto blocked=seed;
    const auto missing=blocked.update(interrupt(image,f,82),144);
    discovered(missing);assert(!missing.guidance.result.valid && !missing.guidance.result.target_found);
    discovered(blocked.update(image,155)); // 目标恢复不需要重新发现右环。
    auto lost=seed;auto unknown=image.clone();unknown.row(80).setTo(125);
    assert(lost.update(unknown,144).ring.status.stage==RingPatchStage::Discover);
    assert(lost.update(unknown,223).ring.status.stage==RingPatchStage::Discover);
    assert(!lost.update(unknown,224).active()); // 连续缺证据80ms释放，不能无限保留。
    assert(!lost.update(image,235).active()); // 释放后的首次识别仍须重新确认。
    auto gap=seed;assert(!gap.update(image,634).active()); // >500ms断流不沿用发现。
    // 初次发现的双A否决不变；已经确认的阶段不套用初态角点否决。
    Replay cross;
    for(unsigned i=0;i<13;++i)assert(!cross.update(load(argv[3],80),1+11*i).active());
    // 实际斜入右环：缺采一帧后仍须当前近端A/P合格，不能跳过补线直接右转。
    Replay entry;
    for(unsigned n=1;n<=69;++n) {
        const auto current=load(argv[2],n);
        const auto time=1+unsigned(std::llround((n-1)*1000./9.78))+(n>64?22:0);
        const auto r=entry.update(current,time,n>=64); // 早期十字门控只属于主程序，不要求调试窗口同步。
        if(n==64) {
            auto masked=current.clone();masked.row(80).setTo(125);
            const auto held=entry.update(masked,time+11);
            assert(held.ring.status.stage==RingPatchStage::Discover && !held.guidance.result.valid);
        }
        if(n==66) {
            assert(r.ring.status.stage==RingPatchStage::FirstSeen);
            assert(r.ring.features.a.y>=65 && r.ring.features.p.x>=0);
            assert(r.ring.patch.reason==RingPatchReason::Ready && r.guidance.result.valid);
        }
        if(n==69)assert(r.ring.status.stage==RingPatchStage::InitialEntry && r.selected_route==RingRoute::Right);
    }
    std::cout<<"PASS right discovery: current 55..80 target, single-frame hold, invalid stays invalid, evidence timeout/gap, cross veto and real AP handoff\n";
}
