#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
cv::Mat scene(bool attached) {
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    for(int y=25;y<=92;++y)
        image.row(y).colRange(y>=60?70-(y-59)/2:20,131-(92-y)/2).setTo(255);
    const cv::Point island[]={{55,34},{81,40},{55,46}};
    cv::fillConvexPoly(image,island,3,cv::Scalar(0));
    if(attached)cv::line(image,{0,40},{55,40},cv::Scalar(0),2);
    return image;
}
vision::RingPatchFrame feed(vision::RingPatchMachine& machine,const cv::Mat& image,unsigned time) {
    const auto start=vision::find_start_line(image,27,6);vision::BorderTrace l,r;
    vision::trace_borders(image,start,l,r,25);return machine.update(image,start,l,r,time,25);
}
}
int main(int argc,char** argv) {
    using namespace vision;
    for(bool mirrored:{false,true}) {
        const auto view=[&](cv::Mat image) {if(mirrored)cv::flip(image,image,1);return image;};
        RingPatchMachine tracking;assert(tracking.start(mirrored?RingSide::Right:RingSide::Left));
        assert(tracking.advance(RingPatchStage::FirstSeen));
        const cv::Point point(mirrored?77:82,40);
        assert(feed(tracking,view(scene(false)),1).features.p==point);
        const auto v=feed(tracking,view(scene(true)),34);
        assert(v.features.p.x<0 && v.patch.points.empty());
        assert(feed(tracking,view(scene(false)),67).features.p==point);
        // P缺失时仍找当前入口V；不能先把无效x=-1作右环坐标反射。
        auto branch=scene(false);branch.rowRange(25,93).setTo(0);
        for(int y=25;y<=92;++y)branch.row(y).colRange(20,131-(92-y)/2).setTo(255);
        cv::rectangle(branch,{0,25},{70,58},cv::Scalar(0),cv::FILLED);
        const auto current=view(branch);
        const auto missing=feed(tracking,current,100);
        assert(missing.features.p.x<0 && missing.features.entry_v.x>=0 && missing.features.a_held);
        assert(feed(tracking,current,180).status.stage==RingPatchStage::InitialEntry);
    }
    assert(argc==3);std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor;
    unsigned far=0,near=0;bool patched=false;
    for(unsigned i=0;i<60;++i) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,i+1,1+std::llround(i*1000./30),25);
        const auto& out=f.result;
        if(out.ring.status.stage==RingPatchStage::Discover) {
            ++far;assert(out.ring.features.p.x<0 && out.ring.patch.points.empty());
            assert(out.selected_route==RingRoute::Straight && out.selected_boundary==RingSide::Right);
            assert(out.guidance.result.valid && out.guidance.result.target_y==55);
        }
        if(out.ring.status.stage==RingPatchStage::FirstSeen) {
            if(!patched)assert(out.ring.features.a.y>=65 && !out.ring.features.a_held);
            patched=true;++near;
        }
        if(i==40) {
            // 将已锁黑岛接成外支路：本帧撤销P/AP，但仍沿当前右边线直行，下一帧重获真P。
            auto connected=image.clone();const auto point=out.ring.features.p;assert(point.x>=0);
            cv::line(connected,{0,point.y},{point.x-1,point.y},cv::Scalar(0),1);
            auto copy=processor;
            const auto bad=copy.update(connected,camera_debug_config(),{},H,inverse,1000,1350,25);
            assert(bad.result.ring.features.p.x<0 && bad.result.ring.patch.points.empty());
            assert(bad.result.selected_route==RingRoute::Straight && bad.result.guidance.result.valid);
            assert(bad.result.guidance.result.source==PathSource::RightNormal);
        }
    }
    assert(far>=20 && near>0);
    RingPatchMachine negative;std::ifstream cross(argv[2],std::ios::binary);assert(cross);
    for(unsigned i=0;i<162;++i) {
        cv::Mat image(120,160,CV_8UC1);cross.read(reinterpret_cast<char*>(image.data),19200);assert(cross);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        assert(feed(negative,image,1+std::llround(i*1000./30)).status.stage==RingPatchStage::Normal);
    }
    std::cout<<"PASS: attached V cannot remain P; reacquires actual island; far approach right/55/no AP; near A enables AP\n";
}
