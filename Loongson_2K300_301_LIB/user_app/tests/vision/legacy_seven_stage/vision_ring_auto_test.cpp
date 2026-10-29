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
            now+=93; // 原录像约10.732 FPS；连续回放使用对应的采样间隔。
            const auto f=machine.update(b,start,l,r,now,25);
            if(f.status.stage!=RingPatchStage::Normal) assert(f.status.side==(mirror?RingSide::Right:RingSide::Left));
            return f;
        };
        // 下游2～7事件回归显式从历史阶段2位置开始；新1→2规则另由first_hold检查。
        assert(machine.start(mirror?RingSide::Right:RingSide::Left));
        assert(machine.advance(RingPatchStage::InitialEntry));
        bool entered[8]={};unsigned completed=0;
        entered[2]=true;
        for (int n=132;n<=287;++n)
        {
            const auto before=machine.status();
            const auto f=feed(n);
            if (!f.transitioned) continue;
            const unsigned stage=static_cast<unsigned>(f.status.stage);
            assert(stage==(static_cast<unsigned>(before.stage)+1)%8);
            if (!stage) { ++completed;continue; }
            assert(!entered[stage]);entered[stage]=true;
            if (stage==7) assert(f.follow_boundary==(mirror?RingSide::Left:RingSide::Right));
            auto paused=machine;
            auto b=read(n);if(mirror)cv::flip(b,b,1);
            const auto seed=find_start_line(b,27,6);
            BorderTrace l,r;trace_borders(b,seed,l,r,25);
            for(unsigned k=1;k<=30;++k)
                assert(paused.update(b,seed,l,r,now+k*100,25).status.stage==f.status.stage);
        }
        for(unsigned stage=2;stage<=7;++stage) assert(entered[stage]);
        assert(completed==1 && machine.status().stage==RingPatchStage::Normal);
        machine.reset();assert(machine.status().stage==RingPatchStage::Normal && machine.status().side==RingSide::None);
        // 重复/倒退时间戳、无起点图像不构成阶段事件；长断流后也不能把消失当作出环。
        auto b=read(118);if(mirror)cv::flip(b,b,1);
        const auto s=find_start_line(b,27,6);BorderTrace l,r;trace_borders(b,s,l,r,25);
        machine.update(b,s,l,r,1000,25);
        assert(machine.update(b,s,l,r,1000,25).reason==RingFrameReason::BadInput);
        assert(machine.status().stage==RingPatchStage::Normal);
        machine.reset();assert(machine.start(mirror?RingSide::Right:RingSide::Left));
        assert(machine.advance(RingPatchStage::InitialEntry));feed(132);feed(132);
        now+=1000;assert(feed(132).status.stage==RingPatchStage::InitialEntry);
        for(int i=0;i<10;++i)assert(feed(132).status.stage==RingPatchStage::InitialEntry);
        cv::Mat bad(120,160,CV_8UC1,cv::Scalar(kRoadInvalid));
        assert(machine.update(bad,{}, {},{},now+1,25).reason==RingFrameReason::BadInput);
        assert(machine.status().stage==RingPatchStage::InitialEntry);
    }
    std::cout<<"PASS: seeded downstream 2..7..0, mirror, paused-frame holds, reset and timestamp/loss guards; not whole-ring acceptance\n";
}
