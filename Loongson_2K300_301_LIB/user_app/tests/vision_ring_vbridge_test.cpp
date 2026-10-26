#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <cmath>
#include <iostream>

int main(int argc,char**argv)
{
    using namespace vision;
    assert(argc==2);
    cv::Mat original(120,160,CV_8UC1);
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    input.seekg(323*19200);input.read(reinterpret_cast<char*>(original.data),19200);assert(input);
    for(bool mirror:{false,true}) for(bool blocked:{false,true})
    {
        auto image=original.clone();
        if(blocked)image.col(0).setTo(kRoadInvalid);
        if(mirror)cv::flip(image,image,1);
        const auto saved=image.clone();
        const auto start=find_start_line(image,27,6);
        BorderTrace l,r;trace_borders(image,start,l,r,25);
        RingPatchMachine machine;assert(machine.start(mirror?RingSide::Right:RingSide::Left));
        for(unsigned s=2;s<=6;++s)assert(machine.advance(static_cast<RingPatchStage>(s)));
        const auto f=machine.update(image,start,l,r,1,25);
        assert(f.status.stage==RingPatchStage::ExitApproach);
        if(blocked)assert(f.reason!=RingFrameReason::Ready && f.patch.points.empty());
        else
        {
            assert(f.reason==RingFrameReason::Ready);
            assert(f.patch.boundary==(mirror?RingSide::Left:RingSide::Right));
            assert(f.patch.points.front()==cv::Point2f(mirror?65:94,68));
            assert(f.patch.points.back()==cv::Point2f(mirror?159:0,55));
            cv::Point previous;bool first=true;
            for(auto p:f.patch.points)
            {
                const int cx=std::lround(mirror?159-p.x:p.x);
                const cv::Point q(mirror?159-cx:cx,p.y);
                if(first){previous=q;first=false;}
                cv::LineIterator pixels(image,previous,q,8);
                for(int i=0;i<pixels.count;++i,++pixels)assert(**pixels==255);
                previous=q;
            }
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
    }
    std::cout<<"PASS: frame324 V-to-supported upper exit, mirrored side, white-only bridge, unknown exit refused, input immutable\n";
}
