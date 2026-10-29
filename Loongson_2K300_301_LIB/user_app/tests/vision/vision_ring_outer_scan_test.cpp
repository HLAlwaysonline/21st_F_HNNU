#include "../../vision/vision_ring_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace
{
void check_pixels(const cv::Mat& image,const vision::BorderTrace& trace,
    int top=25,int bottom=92)
{
    using namespace vision;
    for(std::size_t i=0;i<trace.points.size();++i)
    {
        const auto p=trace.points[i];
        assert(p.x>=0 && p.x<image.cols && p.y>=top && p.y<=bottom);
        assert(road_pixel_at(image,p.x,p.y)==kRoadWhite);
        assert(!vehicle_occluded(p.x,p.y,image.size()));
        if(i)
        {
            const auto d=p-trace.points[i-1];
            assert(std::abs(d.x)<=1 && std::abs(d.y)<=1 && d!=cv::Point());
        }
    }
}
}

int main(int argc,char** argv)
{
    using namespace vision;
    assert(argc<=2);
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(kRoadWhite));
    cv::rectangle(image,{0,25},{76,45},cv::Scalar(kRoadBlack),cv::FILLED);
    const auto saved=image.clone();
    const cv::Point v(77,45);
    const auto scan=trace_ring_outer(image,v,RingSide::Left,25,92);
    assert(scan.points.size()>70 && scan.points.front()==v);
    assert(scan.points[1].x<v.x && scan.points.back().x==0);
    assert(scan.stop_reason==BorderStopReason::ReachedLimit);
    for(auto p:scan.points) assert(p.x<=v.x);
    check_pixels(image,scan);
    assert(cv::norm(image,saved,cv::NORM_INF)==0);

    cv::Mat mirrored;cv::flip(image,mirrored,1);
    const auto reverse=trace_ring_outer(mirrored,{82,45},RingSide::Right,25,92);
    assert(reverse.points.size()==scan.points.size());
    for(std::size_t i=0;i<scan.points.size();++i)
        assert(reverse.points[i]==cv::Point(159-scan.points[i].x,scan.points[i].y));
    check_pixels(mirrored,reverse);

    auto unknown=image.clone();unknown.at<std::uint8_t>(46,60)=kRoadInvalid;
    const auto stopped=trace_ring_outer(unknown,v,RingSide::Left,25,92);
    assert(stopped.invalid_samples==1 && stopped.points.size()<scan.points.size());
    assert(observed_border_size(stopped)<stopped.points.size());
    for(auto p:stopped.points) assert(p.x>60);
    check_pixels(unknown,stopped);
    assert(trace_ring_outer(unknown,{60,46},RingSide::Left,25,92).points.empty());

    // 闭合黑块只能沿同一轮廓绕一圈；不允许以闭环重新接回旧路线。
    cv::Mat loop(120,160,CV_8UC1,cv::Scalar(kRoadWhite));
    cv::rectangle(loop,{50,35},{76,45},cv::Scalar(kRoadBlack),cv::FILLED);
    const auto closed=trace_ring_outer(loop,v,RingSide::Left,25,92);
    assert(closed.stop_reason==BorderStopReason::TurnLimit && closed.points.size()<100);
    check_pixels(loop,closed);
    const auto limited=trace_ring_outer(image,v,RingSide::Left,25,92,3);
    assert(limited.points.size()==4 && limited.stop_reason==BorderStopReason::StepLimit);
    check_pixels(image,limited);

    cv::Mat car(120,160,CV_8UC1,cv::Scalar(kRoadWhite));
    cv::rectangle(car,{0,25},{80,90},cv::Scalar(kRoadBlack),cv::FILLED);
    assert(trace_ring_outer(car,{81,90},RingSide::Left,25,92).points.empty());
    assert(trace_ring_outer(image,v,RingSide::None,25,92).points.empty());
    assert(trace_ring_outer(image,v,RingSide::Left,46,92).points.empty());
    assert(trace_ring_outer(image,v,RingSide::Left,25,92,0).points.empty());
    assert(trace_ring_outer(image,{159,45},RingSide::Left,25,92).points.empty());

    if(argc==2)
    {
        std::ifstream input(argv[1],std::ios::binary);assert(input);
        cv::Mat frame(120,160,CV_8UC1);
        input.seekg(121*19200);input.read(reinterpret_cast<char*>(frame.data),19200);assert(input);
        const auto original=frame.clone();
        const auto outer=trace_ring_outer(frame,v,RingSide::Left,25,92);
        assert(outer.points.size()>20 && outer.points.front()==v && outer.points[1].x<v.x);
        for(std::size_t i=0;i<std::min<std::size_t>(20,outer.points.size());++i)
            assert(outer.points[i].x<=v.x);
        check_pixels(frame,outer);
        assert(cv::norm(frame,original,cv::NORM_INF)==0);
        std::cout<<"F122 outer points="<<outer.points.size()<<" endpoint="<<outer.points.back()<<'\n';
    }
    std::cout<<"PASS: V-seeded leftward outer scan, mirror, observed white ROI, Unknown stop, bounded loop and immutable input\n";
}
