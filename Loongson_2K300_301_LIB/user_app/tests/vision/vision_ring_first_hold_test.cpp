#include "vision_ring_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

namespace {
cv::Mat scene(bool has_a,int p_y,bool mirror=false,int tip_x=81) {
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    for(int y=25;y<=92;++y) {
        const int left=has_a?(y>=60?70-(y-60+1)/2:20):20;
        const int right=130-(92-y)/2;
        image.row(y).colRange(left,right+1).setTo(255);
    }
    if(p_y>=0) {
        const cv::Point island[]={{tip_x-26,p_y-6},{tip_x,p_y},{tip_x-26,p_y+6}};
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
void start_ap(vision::RingPatchMachine& machine,bool mirror) {
    // AP模块镜像回归采用手动阶段入口，不把尚未启用的右环自动流程当作已验收。
    assert(machine.start(mirror?vision::RingSide::Right:vision::RingSide::Left));
    assert(machine.advance(vision::RingPatchStage::FirstSeen));
}
}

int main() {
    using namespace vision;
    for(bool mirror:{false,true}) {
        RingPatchMachine machine;
        start_ap(machine,mirror);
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
        const auto returned=feed(machine,scene(true,55,mirror),200);
        assert(returned.features.a_held && returned.features.a==a); // 本阶段不把新角点重新认成A。
        feed(machine,scene(false,72,mirror),240);
        assert(feed(machine,scene(false,83,mirror),320).status.stage==RingPatchStage::FirstSeen);
        auto near=scene(false,84);
        cv::rectangle(near,{0,25},{94,42},cv::Scalar(0),cv::FILLED);
        if(mirror)cv::flip(near,near,1);
        assert(feed(machine,near,400).status.stage==RingPatchStage::FirstSeen);
        assert(feed(machine,near,480).status.stage==RingPatchStage::InitialEntry);

        machine.reset();start_ap(machine,mirror);feed(machine,first,1000);feed(machine,first,1080);
        auto blocked=scene(false,40,mirror);blocked.at<unsigned char>(50,mirror?83:76)=0;
        const auto rejected=feed(machine,blocked,1160);
        assert(rejected.status.stage==RingPatchStage::FirstSeen);
        assert(rejected.reason==RingFrameReason::Ready && !rejected.patch.points.empty());
        const auto missing=feed(machine,scene(false,-1,mirror),1240);
        assert(missing.status.stage==RingPatchStage::FirstSeen && missing.features.p.x<0);
        auto branch=scene(false,-1);
        cv::rectangle(branch,{0,25},{70,58},cv::Scalar(0),cv::FILLED);
        if(mirror) cv::flip(branch,branch,1);
        const auto bs=find_start_line(branch,27,6);BorderTrace bl,br;trace_borders(branch,bs,bl,br,25);
        const auto iv=locate_ring_entry(branch,bs,bl,br,{RingPatchStage::InitialEntry,
            mirror?RingSide::Right:RingSide::Left},25);
        assert(iv.features.entry_v.x>=0 && iv.features.inner_v.x<0);
        assert(feed(machine,branch,1320).status.stage==RingPatchStage::FirstSeen);
        assert(feed(machine,branch,1400).status.stage==RingPatchStage::FirstSeen);
        // 长断流和reset都清除A缓存，禁止从上一段画面借坐标。
        const auto gap=feed(machine,moved,2000);
        assert(gap.status.stage==RingPatchStage::FirstSeen && gap.features.a.x<0);
        machine.reset();assert(feed(machine,moved,2100).status.stage==RingPatchStage::Normal);
    }
    for(bool mirror:{false,true}) {
        RingPatchMachine machine;start_ap(machine,mirror);
        feed(machine,scene(true,40,mirror),0);feed(machine,scene(true,40,mirror),80);
        auto image=scene(false,55);
        image.at<unsigned char>(91,131)=255;image.at<unsigned char>(92,132)=255;
        if(mirror)cv::flip(image,image,1);
        const auto s=find_start_line(image,27,6);BorderTrace l,r;trace_borders(image,s,l,r,25);
        assert(observed_border_size(mirror?l:r)==3);
        const auto f=machine.update(image,s,l,r,160,25);
        assert(f.reason==RingFrameReason::Ready && f.features.a_held && f.features.p.y==55);
        for(int n=1;n<=5;++n) {
            auto moved=scene(false,55-2*n,false,81+2*n);
            moved.at<unsigned char>(91,131)=255;moved.at<unsigned char>(92,132)=255;
            if(mirror)cv::flip(moved,moved,1);
            const auto current=feed(machine,moved,160+16*n);
            assert(current.reason==RingFrameReason::Ready && current.features.p.y==55-2*n);
        }
        assert(feed(machine,scene(false,34,mirror,101),256).features.p.x<0);
        auto missing=scene(false,-1);
        missing.at<unsigned char>(91,131)=255;missing.at<unsigned char>(92,132)=255;
        if(mirror)cv::flip(missing,missing,1);
        assert(feed(machine,missing,272).features.p.x<0); // 无当前黑岛，不得借用旧P。
        for(int invalid=0;invalid<4;++invalid) {
            auto bad=scene(false,55);
            bad.at<unsigned char>(91,131)=255;bad.at<unsigned char>(92,132)=255;
            if(invalid==0)bad.at<unsigned char>(55,60)=1;
            else cv::line(bad,{55,55},invalid==3?cv::Point(159,55):cv::Point(55,invalid==1?25:92),cv::Scalar(0));
            if(mirror)cv::flip(bad,bad,1);
            assert(feed(machine,bad,288+16*invalid).features.p.x<0);
        }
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
        auto image=scene(false,55);
        if(blocked) cv::rectangle(image,{85,54},{104,56},cv::Scalar(0),cv::FILLED);
        const auto before=image.clone();const auto f=run(image,3);
        assert(f.ring.features.a_held);
        if(blocked) assert(!f.guidance.result.valid);
        else assert(std::string(f.guidance.reason)!="RING_ANCHOR_MISSING" && !f.guidance.center.empty());
        assert(cv::norm(image,before,cv::NORM_INF)==0);
    }
    std::cout<<"PASS: stage2 held A/current P, stage3 ROI handoff, AP-only mirror, blocked-center/gap/reset guards\n";
}
