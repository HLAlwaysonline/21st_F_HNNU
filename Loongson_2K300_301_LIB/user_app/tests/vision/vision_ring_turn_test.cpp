#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <iostream>

int main(int argc,char** argv)
{
    using namespace vision;
    assert(argc==2);
    const StartLine seed{true,92,30,130};
    RingPatchFeatures features;features.outer_v={110,55};
    const auto geometry=make_ring_patch({RingPatchStage::EntryTurn,RingSide::Left},
        features,seed,{160,120},25);
    // 图像角点不是本帧外边界起点。
    assert(geometry.reason==RingPatchReason::Ready);
    assert(geometry.points.front()==cv::Point2f(130,92));
    for(int number:{145,149,158,160}) for(bool mirror:{false,true})
    {
        cv::Mat image(120,160,CV_8UC1);
        std::ifstream input(argv[1],std::ios::binary);assert(input);
        input.seekg((number-1)*19200);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        if(mirror)cv::flip(image,image,1);
        const auto saved=image.clone();
        const auto start=find_start_line(image,27,6);
        BorderTrace l,r;trace_borders(image,start,l,r,25);
        RingPatchMachine machine;assert(machine.start(mirror?RingSide::Right:RingSide::Left));
        for(unsigned s=2;s<=4;++s)assert(machine.advance(static_cast<RingPatchStage>(s)));
        const auto f=machine.update(image,start,l,r,1,25);
        assert(f.status.stage==RingPatchStage::EntryTurn && !f.transitioned);
        assert(f.patch.points.empty());
        if(number==158)
            assert(f.reason!=RingFrameReason::Ordinary); // 画框I前无真实前缀，不能借此开放回退。
        else
        {
            assert(f.reason==RingFrameReason::Ordinary);
            if(number==145)assert(f.blocked.x>=0); // 补线失败证据仍保留。
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        const auto repeated=machine.update(image,start,l,r,1,25);
        assert(repeated.reason==RingFrameReason::BadInput);
    }
    std::cout<<"PASS: entry-turn uses actual seed; blocked/missing bridge permits separate current-frame path validation; frame-edge-only input refused; mirror and input unchanged\n";
}
