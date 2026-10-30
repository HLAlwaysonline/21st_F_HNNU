#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

int main()
{
    using namespace vision;
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    for(int y=25;y<120;++y)
    {
        const int l=y>=60?70-(y-60+1)/2:70;
        const int r=130-(92-y)/2;
        image.row(y).colRange(l,r+1).setTo(255);
        if(y>=30 && y<60)image.row(y).colRange(20,r+1).setTo(255);
    }
    const cv::Point island[]={{55,34},{81,40},{55,46}};
    cv::fillConvexPoly(image,island,3,cv::Scalar(0));
    const auto detect=[](const cv::Mat& binary,RingSide side) {
        const auto start=find_start_line(binary,27,6);
        BorderTrace l,r;trace_borders(binary,start,l,r,25);
        return locate_ring_ap(binary,start,l,r,side,25);
    };
    const auto saved=image.clone();
    const auto left=detect(image,RingSide::Left);
    assert(left.reason==RingAPReason::Ready);
    assert(left.features.a==cv::Point(70,60));
    assert(left.features.p==cv::Point(82,40)); // 黑岛凸点，不是外轮廓返回处(70,30)。
    assert(left.patch.reason==RingPatchReason::Ready && left.patch.boundary==RingSide::Left);
    assert(left.patch.points.front()==cv::Point2f(70,60) && left.patch.points.back()==cv::Point2f(82,40));
    assert(cv::norm(image,saved,cv::NORM_INF)==0);
    cv::Mat mirrored;cv::flip(image,mirrored,1);
    const auto right=detect(mirrored,RingSide::Right);
    assert(right.reason==RingAPReason::Ready && right.features.a==cv::Point(89,60));
    assert(right.features.p==cv::Point(77,40) && right.patch.boundary==RingSide::Right);
    for(int value:{kRoadBlack,kRoadInvalid})
    {
        auto blocked=image.clone();blocked.at<unsigned char>(50,76)=value;
        const auto result=detect(blocked,RingSide::Left);
        assert(result.reason==RingAPReason::PatchBlocked && result.patch.points.empty());
        for (bool mirror:{false,true})
        {
            cv::Mat input=blocked.clone();if (mirror)cv::flip(input,input,1);
            const auto before=input.clone();
            const auto s=find_start_line(input,27,6);
            BorderTrace bl,br;trace_borders(input,s,bl,br,25);
            RingPatchMachine machine;
            machine.update(input,s,bl,br,0,25);
            assert(machine.update(input,s,bl,br,40,25).status.stage==RingPatchStage::Normal);
            const auto f=machine.update(input,s,bl,br,80,25);
            assert(f.status.stage==RingPatchStage::Discover);
            assert(f.status.side==(mirror?RingSide::Right:RingSide::Left));
            assert(f.reason==RingFrameReason::Ordinary && f.patch.points.empty());
            assert(f.features.a.x>=0 && f.features.p.x<0); // A在60行，默认65行以前不锁P。
            const auto next=machine.update(input,s,bl,br,120,25);
            assert(next.status.stage==RingPatchStage::Discover && next.patch.points.empty());
            RingPatchTuning near;near.a_near_y=60;
            machine.update(input,s,bl,br,160,25,near);
            const auto confirmed=machine.update(input,s,bl,br,240,25,near);
            if(mirror)assert(confirmed.status.stage==RingPatchStage::Discover && confirmed.patch.points.empty());
            else assert(confirmed.status.stage==RingPatchStage::FirstSeen && confirmed.reason==RingFrameReason::Ready && !confirmed.patch.points.empty());
            assert(cv::norm(input,before,cv::NORM_INF)==0);
        }
    }
    auto no_island=image.clone();cv::fillConvexPoly(no_island,island,3,cv::Scalar(255));
    assert(detect(no_island,RingSide::Left).reason!=RingAPReason::Ready);
    auto connected=image.clone();cv::line(connected,{0,40},{55,40},cv::Scalar(0),1);
    assert(detect(connected,RingSide::Left).features.p.x<0); // 细支路连到画框也不是封闭岛。
    auto straight=image.clone();
    for(int y=25;y<60;++y)straight.row(y).colRange(0,70).setTo(0);
    assert(detect(straight,RingSide::Left).reason!=RingAPReason::Ready);
    auto cross=image.clone();cross.rowRange(30,60).setTo(255);
    assert(detect(cross,RingSide::Left).reason!=RingAPReason::Ready);
    assert(detect(image,RingSide::None).reason==RingAPReason::BadInput);
    assert(locate_ring_ap(image,{}, {},{},RingSide::Left,25).reason==RingAPReason::BadInput);
    const auto start=find_start_line(image,27,6);
    BorderTrace l,r;trace_borders(image,start,l,r,25);
    auto disconnected=l;disconnected.points[1].x+=5;
    assert(locate_ring_ap(image,start,disconnected,r,RingSide::Left,25).reason==RingAPReason::BadInput);
    auto invalid=l;invalid.stop_reason=BorderStopReason::InvalidSeed;
    assert(locate_ring_ap(image,start,invalid,r,RingSide::Left,25).reason==RingAPReason::BadInput);
    auto auxiliary=l;auxiliary.invalid_samples=1;auxiliary.invalid_side_indices.clear();
    assert(locate_ring_ap(image,start,auxiliary,r,RingSide::Left,25).reason!=RingAPReason::Ready);
    cv::Mat enlarged;cv::resize(image,enlarged,{320,240},0,0,cv::INTER_NEAREST);
    const auto large_start=find_start_line(enlarged,55,12);
    trace_borders(enlarged,large_start,l,r,50);
    const auto large=locate_ring_ap(enlarged,large_start,l,r,RingSide::Left,50);
    assert(large.reason==RingAPReason::Ready);
    assert(cv::norm(large.features.a-cv::Point(140,120))<=2);
    assert(cv::norm(large.features.p-cv::Point(164,80))<=2);
    std::cout<<"PASS: real 8-neighbor trace -> A/P -> white finite patch; mirrored, missing and blocked guards\n";
}
