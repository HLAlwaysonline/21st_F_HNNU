#include "vision_ring_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

namespace {
cv::Mat scene(bool has_a,int p_y,bool mirror=false) {
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    for(int y=25;y<=92;++y) {
        const int left=has_a?(y>=60?70-(y-60+1)/2:20):20;
        const int right=130-(92-y)/2;
        image.row(y).colRange(left,right+1).setTo(255);
    }
    if(p_y>=0) {
        const cv::Point island[]={{55,p_y-6},{81,p_y},{55,p_y+6}};
        cv::fillConvexPoly(image,island,3,cv::Scalar(0));
    }
    if(mirror) cv::flip(image,image,1);
    return image;
}
vision::RingPatchFrame feed(vision::RingPatchMachine& machine,const cv::Mat& image,std::uint64_t time) {
    const auto start=vision::find_start_line(image,27,6);
    vision::BorderTrace l,r;vision::trace_borders(image,start,l,r,25);
    return machine.update(image,start,l,r,time,25);
}
}

int main() {
    using namespace vision;
    for(bool mirror:{false,true}) {
        RingPatchMachine machine;
        const auto first=scene(true,40,mirror);
        feed(machine,first,0);
        const auto entered=feed(machine,first,80);
        assert(entered.status.stage==RingPatchStage::FirstSeen);
        const auto a=entered.features.a;
        assert(a==cv::Point(mirror?89:70,60));
        const auto moved=scene(false,55,mirror),saved=moved.clone();
        const auto held=feed(machine,moved,160);
        // A先离开可检测轮廓，仍应连接最后A与本帧P，不能因缺A丢掉整条补线。
        assert(held.status.stage==RingPatchStage::FirstSeen);
        assert(held.features.a==a && held.features.p==cv::Point(mirror?77:82,55));
        assert(held.features.a_held);
        assert(held.reason==RingFrameReason::Ready && !held.patch.points.empty());
        assert(cv::norm(moved,saved,cv::NORM_INF)==0);
        feed(machine,scene(false,72,mirror),240);
        assert(feed(machine,scene(false,83,mirror),320).status.stage==RingPatchStage::FirstSeen);
        const auto near=scene(false,84,mirror);
        assert(feed(machine,near,400).status.stage==RingPatchStage::FirstSeen);
        assert(feed(machine,near,480).status.stage==RingPatchStage::InitialEntry);

        machine.reset();feed(machine,first,1000);feed(machine,first,1080);
        auto blocked=scene(false,40,mirror);blocked.at<unsigned char>(50,mirror?83:76)=0;
        const auto rejected=feed(machine,blocked,1160);
        assert(rejected.status.stage==RingPatchStage::FirstSeen);
        assert(rejected.reason==RingFrameReason::Blocked && rejected.patch.points.empty());
        const auto missing=feed(machine,scene(false,-1,mirror),1240);
        assert(missing.status.stage==RingPatchStage::FirstSeen && missing.features.p.x<0);
        auto branch=scene(false,-1);
        cv::rectangle(branch,{0,25},{70,58},cv::Scalar(0),cv::FILLED);
        if(mirror) cv::flip(branch,branch,1);
        const auto bs=find_start_line(branch,27,6);BorderTrace bl,br;trace_borders(branch,bs,bl,br,25);
        const auto iv=locate_ring_entry(branch,bs,bl,br,{RingPatchStage::InitialEntry,
            mirror?RingSide::Right:RingSide::Left},25);
        assert(iv.features.inner_v.x>=0);
        assert(feed(machine,branch,1320).status.stage==RingPatchStage::FirstSeen);
        assert(feed(machine,branch,1400).status.stage==RingPatchStage::FirstSeen);
        // 长断流和reset都清除A缓存，禁止从上一段画面借坐标。
        const auto gap=feed(machine,moved,2000);
        assert(gap.status.stage==RingPatchStage::FirstSeen && gap.features.a.x<0);
        machine.reset();assert(feed(machine,moved,2100).status.stage==RingPatchStage::Normal);
    }
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    for(bool blocked:{false,true}) {
        RingGuidance guidance;
        const auto config=camera_debug_config();
        const auto run=[&](const cv::Mat& image,int n) {
            const auto s=find_start_line(image,27,6);BorderTrace l,r;trace_borders(image,s,l,r,25);
            return guidance.update(image,s,l,r,H,inverse,config,n,n*80,25);
        };
        run(scene(true,40),1);run(scene(true,40),2);
        auto image=scene(false,55);if(blocked) image.at<unsigned char>(80,39)=0;
        const auto before=image.clone();const auto f=run(image,3);
        assert(f.ring.features.a_held && f.ring.reason==RingFrameReason::Ready);
        if(blocked) assert(std::string(f.guidance.reason)=="RING_ANCHOR_BLOCKED" && !f.guidance.result.valid);
        else assert(std::string(f.guidance.reason)!="RING_ANCHOR_MISSING" && !f.guidance.center.empty());
        assert(cv::norm(image,before,cv::NORM_INF)==0);
    }
    std::cout<<"PASS: hold last A, track current P to ROI bottom, debounce, mirror, no stale P, blocked/gap/reset guards\n";
}
