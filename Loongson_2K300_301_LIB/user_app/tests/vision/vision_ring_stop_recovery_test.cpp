#include "vision_ring_debug.hpp"
#include "cruise_control.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace cruise;
    Config config;config.gyro_z_sign=1;
    int left=0,right=0;RemoteSession session(config,true,[&](int l,int r){left=l;right=r;});
    Input input;input.vision_valid=input.imu_valid=input.ring_vision=true;
    std::uint64_t now=1000000000;
    const auto tick=[&] {now+=5000000;input.vision_ns=input.imu_ns=now;return session.step(input,now);};
    const auto arm=[&] {return session.arm(now,.83,.3,3,1600,1600,0,{2000,4000,0},{},true);};
    tick();assert(!arm());tick();input.vision_valid=false;
    const auto transient=tick();
    if(!session.motor_state(now).ring_cruise)std::cerr<<"one invalid frame permanently disarmed ring cruise\n";
    assert(transient.status==Status::VisionGrace && session.motor_state(now).ring_cruise);
    input.vision_valid=true;assert(tick().status==Status::Ready && session.motor_state(now).ring_cruise);
    input.vision_valid=false;
    for(unsigned i=0;i<100;++i) {tick();if(i%10==0 && i<90)assert(!session.ring_heartbeat(now));}
    assert(left==0 && right==0 && !session.motor_state(now).ring_cruise);
    input.vision_valid=true;tick();assert(left==0 && right==0); // 超期停车后不自动复活。
    assert(argc==2);std::ifstream raw(argv[1],std::ios::binary);assert(raw);
    using namespace vision;
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    std::vector<cv::Mat> recording;
    for(unsigned n=1;n<=337;++n) {
        cv::Mat image(120,160,CV_8UC1);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        recording.push_back(image);
    }
    for(bool mirrored:{false,true}) {
        RingDebugProcessor processor;
        for(unsigned i=0;i<recording.size();++i) {
            cv::Mat image=recording[i];if(mirrored)cv::flip(image,image,1);
            processor.update(image,camera_debug_config(),{},H,inverse,i+1,1+std::llround(i*1000./30),25);
        }
        // 近处环侧裁出画出口：只剩约65～92行的当前白色道路。
        cv::Mat outlet(120,160,CV_8UC1,cv::Scalar(0));
        const cv::Point road[]={{0,64},{23,64},{112,92},{0,92}};
        cv::fillConvexPoly(outlet,road,4,cv::Scalar(255));
        const cv::Point branch[]={{0,25},{0,68},{19,68},{20,66},{0,59}};
        cv::fillConvexPoly(outlet,branch,5,cv::Scalar(0));
        if(mirrored)cv::flip(outlet,outlet,1);
        auto f=processor.update(outlet,camera_debug_config(),{},H,inverse,338,11234,25);
        if(!f.result.guidance.result.valid)std::cerr<<"exit V="<<f.result.ring.features.outer_v<<" reason="<<f.reason<<'\n';
        assert(f.result.ring.status.stage==RingPatchStage::Leaving && f.result.ring.features.outer_v.x>=0);
        assert(f.result.guidance.result.valid && f.result.selected_route==RingRoute::Straight);
        assert(f.result.guidance.result.target_y>=65 && f.result.guidance.result.target_y<=80);
        for(std::size_t i=0;i<f.result.guidance.center.size();++i) {
            const auto p=f.result.guidance.center[i];
            for(int dx=-1;dx<=1;++dx)assert(road_pixel_at(outlet,cvRound(p.x)+dx,cvRound(p.y))==kRoadWhite);
            if(i)assert(cv::norm(p-f.result.guidance.center[i-1])<=1.5);
        }
        // 出口已确认后，当前V短失不能否决本帧仍可核验的直行通道；不画历史补边。
        auto no_v=outlet.clone();if(mirrored)cv::flip(no_v,no_v,1);
        cv::fillConvexPoly(no_v,road,4,cv::Scalar(255));if(mirrored)cv::flip(no_v,no_v,1);
        auto missing_trial=processor;
        const auto missing=missing_trial.update(no_v,camera_debug_config(),{},H,inverse,339,11268,25);
        assert(missing.result.ring.features.outer_v.x<0 && missing.result.ring.patch.points.empty());
        assert(missing.result.selected_route==RingRoute::Straight && missing.result.guidance.result.valid);
        for(int value:{kRoadBlack,kRoadInvalid}) {
            auto broken=outlet.clone();broken.row(82).setTo(value);auto trial=processor;
            const auto bad=trial.update(broken,camera_debug_config(),{},H,inverse,339,11268,25);
            assert(!bad.result.guidance.result.valid);
        }
    }
    std::cout<<"PASS: left/right transient loss recovers, persistent loss stops; clipped current exit yields checked continuous target\n";
}
