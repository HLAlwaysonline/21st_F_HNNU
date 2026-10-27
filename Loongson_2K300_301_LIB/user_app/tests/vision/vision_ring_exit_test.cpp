#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <cmath>
#include <iostream>

// 用户标注视频的7阶段只在此验收；实现不得使用录像帧号或绝对时间切阶段。
int main(int argc,char**argv)
{
    using namespace vision;
    assert(argc==2);
    for (bool mirror:{false,true})
    {
        std::ifstream input(argv[1],std::ios::binary);assert(input);
        RingPatchMachine machine;
        bool entered[8]={};int count=0,exit_frame=0,completed=0;
        for (int n=1;;++n)
        {
            cv::Mat b(120,160,CV_8UC1);
            input.read(reinterpret_cast<char*>(b.data),19200);if (!input)break;
            if (mirror)cv::flip(b,b,1);
            const auto saved=b.clone();
            const auto start=find_start_line(b,27,6);
            BorderTrace l,r;trace_borders(b,start,l,r,25);
            const auto now=static_cast<std::uint64_t>(std::llround((n-1)*1000./30.));
            const auto before=machine.status();
            const auto f=machine.update(b,start,l,r,now,25);
            const unsigned s=static_cast<unsigned>(f.status.stage);
            if (f.transitioned)
            {
                assert(s==(static_cast<unsigned>(before.stage)+1)%8);
                if (s) { assert(!entered[s]);entered[s]=true; }
                else ++completed;
                if (s==7)exit_frame=n;
                if (s==5)
                {
                    // 外V停留在原位置：再过3秒也不能仅靠计时进入6/7。
                    auto paused=machine;
                    for (unsigned k=1;k<=30;++k)
                        assert(paused.update(b,start,l,r,now+k*100,25).status.stage==RingPatchStage::Inside);
                }
                if (s==6)
                {
                    auto gap=machine;
                    for (unsigned k=0;k<10;++k)
                        assert(gap.update(b,start,l,r,now+1000+k*100,25).status.stage==RingPatchStage::ExitApproach);
                }
            }
            if (s==7)
            {
                assert(f.follow_boundary==(mirror?RingSide::Left:RingSide::Right));
                if (!f.patch.points.empty())assert(f.patch.boundary==f.follow_boundary);
            }
            // 新标注明确：约10～11.7秒是6，第二次出口后才是7。
            if (now==4000) assert(s==3);
            if (now==5000) assert(s==4);
            if (now==6500) assert(s==5);
            if (now==10500) assert(s==6);
            if (now>=12200) assert(s==7);
            if (f.reason==RingFrameReason::Ready)
            {
                assert(!f.patch.points.empty());
                cv::Point last;bool first=true;
                for (auto p:f.patch.points)
                {
                    const int cx=std::lround(mirror?159-p.x:p.x);
                    const cv::Point q(mirror?159-cx:cx,p.y);
                    if (first) { last=q;first=false; }
                    cv::LineIterator line(b,last,q,8);
                    for (int i=0;i<line.count;++i,++line)
                        assert(**line==255 && !vehicle_occluded(line.pos().x,line.pos().y,b.size()));
                    last=q;
                }
            }
            else assert(f.patch.points.empty());
            assert(cv::norm(b,saved,cv::NORM_INF)==0);++count;
        }
        // 末尾仍有内侧路口形状，且录屏暂停，不能当成完成并重新识别。
        assert(count==456 && exit_frame>=349 && exit_frame<=367 && completed==0);
        for (unsigned s=1;s<=7;++s)assert(entered[s]);
        // 录像末尾不能结束，不代表永不结束：真正恢复普通道路后必须释放锁定。
        cv::Mat road(120,160,CV_8UC1,cv::Scalar(0));
        const cv::Point polygon[]={{65,0},{95,0},{130,119},{30,119}};
        cv::fillConvexPoly(road,polygon,4,cv::Scalar(255));
        const auto s=find_start_line(road,27,6);
        BorderTrace l,r;trace_borders(road,s,l,r,25);
        for(unsigned k=1;k<=6;++k)
            machine.update(road,s,l,r,15200+k*100,25);
        assert(machine.status().stage==RingPatchStage::Normal);
    }
    std::cout<<"PASS: labelled left-ring stages, second-exit selection, ordered progression, end held at junction, stationary-V hold, mirror and white-only patches\n";
}
