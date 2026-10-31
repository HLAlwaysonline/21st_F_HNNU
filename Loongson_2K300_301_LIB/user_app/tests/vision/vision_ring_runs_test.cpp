#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <fstream>
#include <iostream>

namespace {
using namespace vision;
cv::Mat frame(const char* path,unsigned number) {
    std::ifstream raw(path,std::ios::binary);assert(raw);
    cv::Mat image(120,160,CV_8UC1);
    raw.seekg((number-1)*19200);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
    image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);return image;
}
void check(const cv::Mat& image,const cv::Mat& H,const cv::Mat& inverse,bool right,
    const char* source,unsigned number) {
    MainPathProcessor main;RingDebugProcessor debug;
    MainPathFrame m;RingDebugFrame d;
    for(unsigned i=0;i<13;++i) {
        m=main.update(image,camera_debug_config(),H,inverse,i+1,1+i*11,25);
        d=debug.update(image,camera_debug_config(),{},H,inverse,i+1,1+i*11,25);
        if(m.ring.ring.status.stage!=d.result.ring.status.stage)
            std::cerr<<source<<" F"<<number<<" main/debug stage mismatch\n";
        assert(m.ring.ring.status.stage==d.result.ring.status.stage);
        assert(m.ring.ring.status.side==d.result.ring.status.side);
        if(i<8)assert(!m.ring.active()); // 原80ms确认，不能凭单帧图案接管。
    }
    const bool found=m.ring.ring.status.stage==RingPatchStage::Discover &&
        m.ring.ring.status.side==RingSide::Right;
    if(right?!found:m.ring.active()) {
        std::cerr<<source<<" F"<<number<<" expected right="<<right<<" actual stage="
            <<int(m.ring.ring.status.stage)<<" side="<<int(m.ring.ring.status.side)<<'\n';
        assert(false);
    }
    if(right) {
        assert(m.ring.guidance.result.valid && d.result.guidance.result.valid);
        assert(m.ring.guidance.center==d.result.guidance.center);
        assert(m.ring.selected_boundary==RingSide::Left && m.ring.ring.features.p.x<0);
        assert(!m.ring.guidance.result.ring_debug);
    }
}
}
int main(int argc,char** argv) {
    using namespace vision;assert(argc==6);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    for(unsigned n:{21u,24u,34u,35u})check(frame(argv[1],n),H,inverse,true,"partial right island",n);
    check(frame(argv[2],1),H,inverse,true,"oblique right approach",1);
    // 高度不同的两个A也否决；不能沿用旧的8行高度例外。
    check(frame(argv[2],104),H,inverse,false,"two A",104);
    auto missing=frame(argv[1],21);missing.rowRange(25,33).setTo(0);
    check(missing,H,inverse,false,"missing upper white run",21);
    auto unknown=frame(argv[1],21);unknown.rowRange(25,35).setTo(125);
    check(unknown,H,inverse,false,"unknown evidence",21);
    check(frame(argv[4],70),H,inverse,false,"near-bottom second lower corner",70);
    check(frame(argv[4],388),H,inverse,false,"opposite opening not visible",388);
    check(frame(argv[5],685),H,inverse,false,"pattern below unrelated A",685);
    for(unsigned n:{69u,70u}) {
        auto other_side=frame(argv[1],n);cv::flip(other_side,other_side,1);
        check(other_side,H,inverse,false,"left-ring image with unrelated right-side branch",n);
    }
    const auto update=[](RingPatchMachine& machine,const cv::Mat& image,unsigned time,int scale=1) {
        const auto start=find_start_line(image,28*scale-1,6*scale);
        BorderTrace left,right;trace_borders(image,start,left,right,25*scale);
        return machine.update(image,start,left,right,time,25*scale);
    };
    RingPatchMachine interrupted;
    const auto single=frame(argv[1],21),both=frame(argv[2],104);
    update(interrupted,single,1);update(interrupted,single,56);update(interrupted,both,61);
    update(interrupted,single,76);
    assert(update(interrupted,single,131).status.stage==RingPatchStage::Normal);
    assert(update(interrupted,single,157).status.stage==RingPatchStage::Discover);
    // 用单角的旧片首帧检验比例；新片F21放大后会量化出第二个下角，应保守否决。
    cv::Mat scaled;cv::resize(frame(argv[2],1),scaled,{320,240},0,0,cv::INTER_NEAREST);
    RingPatchMachine doubled;RingPatchFrame large;
    for(unsigned i=0;i<13;++i)large=update(doubled,scaled,1+i*11,2);
    assert(large.status.stage==RingPatchStage::Discover && large.status.side==RingSide::Right);
    MainPathProcessor sequence,mirrored_sequence;std::ifstream approach(argv[1],std::ios::binary);
    cv::Mat current(120,160,CV_8UC1);unsigned frames=0;
    while(approach.read(reinterpret_cast<char*>(current.data),19200)) {
        ++frames;current.rowRange(0,25).setTo(0);current.rowRange(93,120).setTo(0);
        const auto out=sequence.update(current,camera_debug_config(),H,inverse,frames,
            1+std::llround((frames-1)*1000./10.743403),25);
        assert(out.ring.guidance.result.valid); // 新发现不能把原本有效的普通目标变成失效。
        cv::Mat mirrored;cv::flip(current,mirrored,1);
        const auto opposite=mirrored_sequence.update(mirrored,camera_debug_config(),H,inverse,frames,
            1+std::llround((frames-1)*1000./10.743403),25);
        assert(opposite.ring.ring.status.side!=RingSide::Right); // 左环镜像不能误当右环。
    }
    assert(frames==114);
    unsigned poses=0;
    for(int source=3;source<=4;++source) {
        std::ifstream raw(argv[source],std::ios::binary);assert(raw);cv::Mat image(120,160,CV_8UC1);unsigned n=0;
        while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
            ++n;image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
            check(image,H,inverse,false,argv[source],n);++poses;
            cv::Mat mirror;cv::flip(image,mirror,1);check(mirror,H,inverse,false,argv[source],n);++poses;
        }
    }
    assert(poses==2716);
    std::cout<<"PASS real partial/oblique right discovery; current dual-A veto; missing/Unknown runs; "
        <<poses<<" independent negative poses, actual main and debug\n";
}
