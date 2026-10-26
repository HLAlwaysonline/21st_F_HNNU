#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <iostream>

int main(int argc,char**argv)
{
    using namespace vision;
    assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto read=[&](int n) {
        cv::Mat b(120,160,CV_8UC1);input.seekg((n-1)*19200);
        input.read(reinterpret_cast<char*>(b.data),19200);assert(input);return b;
    };
    for(bool mirror:{false,true})
    {
        RingPatchMachine machine;
        std::uint64_t now=0;
        const auto feed=[&](int n) {
            auto b=read(n);if(mirror)cv::flip(b,b,1);
            auto start=find_start_line(b,27,6);BorderTrace l,r;trace_borders(b,start,l,r,25);
            now+=120;
            const auto f=machine.update(b,start,l,r,now,25);
            if(f.status.stage!=RingPatchStage::Normal) assert(f.status.side==(mirror?RingSide::Right:RingSide::Left));
            return f;
        };
        feed(118);assert(feed(118).status.stage==RingPatchStage::FirstSeen);
        for(int i=0;i<30;++i)assert(feed(118).status.stage==RingPatchStage::FirstSeen);
        feed(132);assert(feed(132).status.stage==RingPatchStage::InitialEntry);
        for(int i=0;i<30;++i)assert(feed(132).status.stage==RingPatchStage::InitialEntry); // 暂停画面不能按时间强推。
        feed(147);assert(feed(147).status.stage==RingPatchStage::FirstExit);
        feed(216);const auto turn=feed(216);
        assert(turn.status.stage==RingPatchStage::EntryTurn && turn.reason==RingFrameReason::Blocked);
        assert(turn.patch.points.empty()); // ROI固定下角是黑区，不能硬画。
        // 必须回放角点近移/离场的中间帧；稀疏跳过运动证据不能作为新阶段的正例。
        bool inside=false,approach=false,leaving=false;
        for (int n=217;n<=260;++n)
        {
            const auto f=feed(n);
            inside|=f.status.stage==RingPatchStage::Inside;
            approach|=f.status.stage==RingPatchStage::ExitApproach;
            leaving|=f.status.stage==RingPatchStage::Leaving;
            if (f.status.stage==RingPatchStage::Leaving)
                assert(f.follow_boundary==(mirror?RingSide::Left:RingSide::Right));
        }
        assert(inside && approach && leaving && machine.status().stage==RingPatchStage::Normal);
        machine.reset();assert(machine.status().stage==RingPatchStage::Normal && machine.status().side==RingSide::None);
        // 重复/倒退时间戳、无起点图像不构成阶段事件；长断流后也不能把消失当作出环。
        auto b=read(118);if(mirror)cv::flip(b,b,1);
        const auto s=find_start_line(b,27,6);BorderTrace l,r;trace_borders(b,s,l,r,25);
        machine.update(b,s,l,r,1000,25);
        assert(machine.update(b,s,l,r,1000,25).reason==RingFrameReason::BadInput);
        assert(machine.status().stage==RingPatchStage::Normal);
        machine.reset();feed(118);feed(118);feed(132);feed(132);
        now+=1000;assert(feed(132).status.stage==RingPatchStage::InitialEntry);
        for(int i=0;i<10;++i)assert(feed(132).status.stage==RingPatchStage::InitialEntry);
        cv::Mat bad(120,160,CV_8UC1,cv::Scalar(kRoadInvalid));
        assert(machine.update(bad,{}, {},{},now+1,25).reason==RingFrameReason::BadInput);
        assert(machine.status().stage==RingPatchStage::InitialEntry);
    }
    std::cout<<"PASS: captured visual-event 0..7..0, left/right, paused-frame holds, no black patch, reset and timestamp/loss guards\n";
}
