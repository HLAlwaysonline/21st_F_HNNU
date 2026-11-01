#include "vision_board_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>
using namespace vision;
int main(int argc,char** argv) {
    assert(argc==2);
    std::ifstream file(argv[1],std::ios::binary);assert(file);
    std::vector<cv::Mat> frames;
    for(;;) {
        cv::Mat image(120,160,CV_8UC1);file.read(reinterpret_cast<char*>(image.data),19200);
        if(!file)break;
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);frames.push_back(image);
    }
    assert(frames.size()==117);
    auto timestamp=[](int n) {return 1+std::llround(n*1000/9.79);};
    // Recorded left bypass plus mirrored logic. The mirror is not a second real vehicle trial.
    for(bool right:{false,true}) {
        BoardDebugProcessor engine;std::vector<int> first(7,-1);std::uint64_t id=0;
        for(int i=0;i<117;++i) {
            auto image=frames[i].clone();if(right)cv::flip(image,image,1);
            const auto saved=image.clone();
            const auto f=engine.update(image,i+1,timestamp(i),right?BoardDirection::Right:BoardDirection::Left);
            assert(cv::countNonZero(image!=saved)==0);
            const int stage=static_cast<int>(f.phase);if(first[stage]<0)first[stage]=i+1;
            assert(stage!=6);
            if(stage>0)assert(f.target_id==1);
            if(f.base.observed && f.base.confirmed) {if(!id)id=f.base.id;assert(id==f.base.id);}
            if(!f.base.observed)assert(f.base.current.box.empty());
            if(!f.clipped.empty()) {assert(!f.base.observed);assert(f.clipped.br().y==90);}
            if(stage>=4)assert(f.edge_evidence);
        }
        assert((first==std::vector<int>{1,3,36,40,49,90,-1}));
    }
    // Even after two clipped observations, a sudden disappearance is not a measured exit tail.
    BoardDebugProcessor occluded;
    for(int i=0;i<50;++i) {
        auto image=(i<43?frames[i]:frames[0]).clone();
        if(i>=43)image(cv::Rect(70,45,25,25)).setTo(255);
        const auto f=occluded.update(image,i+1,timestamp(i));
        assert(f.phase!=BoardDebugPhase::Return && f.phase!=BoardDebugPhase::Complete);
        if(i==49)assert(f.phase==BoardDebugPhase::Uncertain);
    }
    BoardDebugProcessor held;
    for(int i=0;i<65;++i) {
        const auto f=held.update(frames[std::min(i,40)],i+1,timestamp(i));
        assert(f.phase!=BoardDebugPhase::Return && f.phase!=BoardDebugPhase::Complete);
        if(i==64)assert(f.phase==BoardDebugPhase::Uncertain);
    }
    // A stationary board and a visually wrong direction must never finish.
    for(bool wrong:{false,true}) {
        BoardDebugProcessor engine;
        for(int i=0;i<117;++i) {
            const auto f=engine.update(wrong?frames[i]:frames[35],i+1,timestamp(i),
                wrong?BoardDirection::Right:BoardDirection::Left);
            assert(f.phase!=BoardDebugPhase::Complete);
        }
    }
    // Erase target from F41 while retaining a centered genuine road: missing is not edge exit.
    BoardDebugProcessor lost;
    for(int i=0;i<45;++i) {
        auto image=(i<40?frames[i]:frames[0]).clone();
        if(i>=40)image(cv::Rect(70,45,25,25)).setTo(255);
        const auto f=lost.update(image,i+1,timestamp(i));
        assert(f.phase!=BoardDebugPhase::Return && f.phase!=BoardDebugPhase::Complete);
        if(i==44)assert(f.phase==BoardDebugPhase::Uncertain);
    }
    // Timestamp/direction changes latch uncertainty; reset restores a fresh search.
    BoardDebugProcessor stale;
    stale.update(frames[0],1,1);
    assert(stale.update(frames[0],2,1).phase==BoardDebugPhase::Uncertain);
    assert(stale.update(frames[0],3,101).phase==BoardDebugPhase::Uncertain);
    stale.reset();stale.update(frames[0],1,1);
    assert(stale.update(frames[0],2,302).phase==BoardDebugPhase::Uncertain);
    stale.reset();stale.update(frames[0],1,1);
    assert(stale.update(frames[0],2,101,BoardDirection::Right).phase==BoardDebugPhase::Uncertain);
    stale.reset();auto gray=frames[0].clone();gray.at<uchar>(60,80)=128;
    assert(stale.update(gray,1,1).phase==BoardDebugPhase::Uncertain);
    stale.reset();assert(stale.update(frames[0],1,1).phase==BoardDebugPhase::Search);
    std::cout<<"PASS 117-frame left / mirror right timeline, input unchanged, no blind completion, time/direction/input gates\n";
}
