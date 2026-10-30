#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
cv::Mat branch(int x,int y,bool mirror=false) {
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    image(cv::Rect(20,25,139,68)).setTo(255);
    if(x>20)cv::rectangle(image,{0,25},{x-1,y},cv::Scalar(0),cv::FILLED);
    if(mirror)cv::flip(image,image,1);
    return image;
}
vision::RingPatchFrame feed(vision::RingPatchMachine& machine,const cv::Mat& image,unsigned time) {
    const auto s=vision::find_start_line(image,27,6);
    vision::BorderTrace l,r;vision::trace_borders(image,s,l,r,25);
    return machine.update(image,s,l,r,time,25);
}
void check_loss() {
    using namespace vision;
    for(bool mirror:{false,true}) {
        RingPatchMachine machine;assert(machine.start(mirror?RingSide::Right:RingSide::Left));
        assert(machine.advance(RingPatchStage::FirstSeen) && machine.advance(RingPatchStage::InitialEntry));
        auto f=feed(machine,branch(80,45,mirror),1);assert(f.reason==RingFrameReason::Ready);
        assert(f.features.entry_v==cv::Point(mirror?79:80,45));
        // 只横移也应能提供离场位移证据，不强制V向下移动。
        for(int x=88;x<=152;x+=8) {
            f=feed(machine,branch(x,45,mirror),2*x);
            if(f.reason!=RingFrameReason::Ready)std::cerr<<"horizontal x="<<x<<" mirror="<<mirror<<" stage="<<int(f.status.stage)<<" reason="<<int(f.reason)<<" V="<<f.features.entry_v<<'\n';
            assert(f.status.stage==RingPatchStage::InitialEntry && f.reason==RingFrameReason::Ready);
            assert(f.features.entry_v==cv::Point(mirror?159-x:x,45));
        }
        f=feed(machine,branch(153,45,mirror),320);assert(f.reason==RingFrameReason::Ready);
        auto unknown=branch(153,45);unknown.at<unsigned char>(45,20)=128;
        if(mirror)cv::flip(unknown,unknown,1);
        for(unsigned time:{336u,384u,432u}) {
            const auto bad=feed(machine,unknown,time);
            assert(bad.status.stage==RingPatchStage::InitialEntry && bad.reason==RingFrameReason::BadInput);
            assert(bad.patch.points.empty()); // 窗口外连通路径未知，不可当作V消失。
        }
        assert(feed(machine,branch(153,45,mirror),448).reason==RingFrameReason::Ready);
        const auto absent=branch(-1,-1,mirror);
        for(unsigned time:{464u,512u,543u}) {
            const auto missing=feed(machine,absent,time);
            assert(missing.status.stage==RingPatchStage::InitialEntry && missing.features.entry_v.x<0 && missing.patch.points.empty());
        }
        assert(feed(machine,absent,544).status.stage==RingPatchStage::Inside);

        machine.reset();assert(machine.start(mirror?RingSide::Right:RingSide::Left));
        assert(machine.advance(RingPatchStage::FirstSeen) && machine.advance(RingPatchStage::InitialEntry));feed(machine,branch(80,45,mirror),600);
        auto noise=branch(-1,-1);cv::rectangle(noise,{74,42},{79,45},cv::Scalar(0),cv::FILLED);
        if(mirror)cv::flip(noise,noise,1);
        for(unsigned time:{616u,696u,776u}) {
            const auto missing=feed(machine,noise,time);
            assert(missing.status.stage==RingPatchStage::InitialEntry && missing.features.entry_v.x<0 && missing.patch.points.empty());
        }
        // 非边缘短暂漏检不转段；恢复后仍重新取当前V。断流则清空离场证据。
        assert(feed(machine,branch(83,47,mirror),792).reason==RingFrameReason::Ready);
        assert(feed(machine,absent,1400).status.stage==RingPatchStage::InitialEntry);
        assert(feed(machine,absent,1480).status.stage==RingPatchStage::InitialEntry);
    }
}

}

int main(int argc,char** argv) {
    using namespace vision;
    assert(argc==2);
    static_assert(static_cast<unsigned>(RingPatchStage::InitialEntry)==3,"entry continuity is stage 3");
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;const bool inverted=cv::invert(H,inverse)!=0;
    assert(inverted);
    check_loss();
    RingDebugProcessor processor;
    unsigned entry_frames=0,patches=0,valid=0,entry=0,exit=0;
    for(unsigned n=1;n<=180;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto saved=image.clone();
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,1+std::llround((n-1)*1000./30),25);
        const auto& ring=f.result.ring;
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        if(n>=122 && n<=159) {
            if(ring.status.stage!=RingPatchStage::InitialEntry)
                std::cerr<<"F"<<n<<" stage="<<int(ring.status.stage)<<" expected stage3\n";
            assert(ring.status.stage==RingPatchStage::InitialEntry);
        }
        if(ring.status.stage==RingPatchStage::InitialEntry) {
            ++entry_frames;if(!entry)entry=n;
            const bool reacquired=std::string(f.result.selection_reason)=="LEFT_OUTER_REACQUIRED";
            assert(f.result.selected_route==RingRoute::Left);
            assert(f.result.selected_boundary==(reacquired?RingSide::Right:RingSide::Left));
            assert(f.result.guidance.center==f.result.candidate_left.center);
            assert(f.result.candidate_right.center.empty());
            if(reacquired)assert(!ring.outer_trace.points.empty() && ring.outer_trace.points.front()==ring.features.entry_v);
            else assert(ring.outer_trace.points.empty());
            if(n<=159) {
                assert(ring.features.entry_v.x>=0);
                assert(ring.reason==RingFrameReason::Ready && !ring.patch.points.empty());
                ++patches;
                const auto midpoint=cv::Point2f((f.start.right_x+159)*.5f,92);
                assert(cv::norm(ring.patch.points.front()-midpoint)<1e-4);
                assert(cv::norm(ring.patch.points.back()-cv::Point2f(ring.features.entry_v))<1e-4);
                if(n==122)assert(ring.features.entry_v==cv::Point(77,45));
                if(n==124)assert(cv::norm(ring.features.entry_v-cv::Point(78,47))<=1);
                if(n==159)assert(cv::norm(ring.features.entry_v-cv::Point(123,87))<=2);
            } else assert(ring.patch.points.empty()); // 离场确认期间也不能输出旧V。
            const auto& path=f.result.guidance;
            for(std::size_t i=0;i<path.center.size();++i) {
                const auto p=path.center[i];
                for(int dx=-1;dx<=1;++dx) {
                    const int x=cvRound(p.x)+dx,y=cvRound(p.y);
                    assert(road_pixel_at(image,x,y)==kRoadWhite && !vehicle_occluded(x,y,image.size()));
                }
                if(i)assert(cv::norm(p-path.center[i-1])<=1.5);
            }
            if(path.result.valid) {
                ++valid;
                int target_y=81;
                cv::Point2f expected(-1,-1);
                for(auto p:path.center) if(cvRound(p.y)>=55 && cvRound(p.y)<target_y) {
                    target_y=cvRound(p.y);expected=p;
                }
                assert(target_y<=80 && path.result.target_found);
                assert(path.result.target_y==target_y && path.result.center_x2==cvRound(expected.x*2));
            }
        } else if(entry && !exit)exit=n;
        for(auto p:f.result.guidance.center) {
            const cv::Point q(cvRound(p.x),cvRound(p.y));
            assert(road_pixel_at(image,q.x,q.y)==kRoadWhite && !vehicle_occluded(q.x,q.y,image.size()));
        }
    }
    assert(entry<=122 && patches>=38 && exit>=163 && exit<=166);
    std::cout<<"PASS stage3 entry="<<entry<<" exit="<<exit<<" stage3="<<entry_frames<<" patch="<<patches<<" valid55to80="<<valid<<'\n';
}
