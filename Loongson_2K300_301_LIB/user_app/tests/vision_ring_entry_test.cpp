#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

int main()
{
    using namespace vision;
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    for(int y=25;y<120;++y)
        image.row(y).colRange(40,131-(92-y)/2).setTo(255);
    const cv::Point island[]={{55,34},{81,40},{55,46}};
    cv::fillConvexPoly(image,island,3,cv::Scalar(0));
    RingPatchMachine machine;
    assert(machine.start(RingSide::Left) && machine.advance(RingPatchStage::InitialEntry));
    const auto detect=[](const cv::Mat& b,const RingPatchStatus& status) {
        const auto start=find_start_line(b,b.cols==160?27:55,b.cols==160?6:12);
        BorderTrace l,r;trace_borders(b,start,l,r,b.cols==160?25:50);
        return locate_ring_entry(b,start,l,r,status,b.cols==160?25:50);
    };
    const auto saved=image.clone();
    const auto start=find_start_line(image,27,6);
    BorderTrace l,r;trace_borders(image,start,l,r,25);
    assert(locate_ring_ap(image,start,l,r,RingSide::Left,25).reason==RingAPReason::NoA);
    const auto result=detect(image,machine.status());
    assert(result.reason==RingAPReason::Ready && result.features.a==cv::Point(-1,-1));
    assert(result.features.p==cv::Point(82,40));
    assert(result.patch.boundary==RingSide::Right && result.patch.points.front()==cv::Point2f(130,92));
    assert(result.patch.points.back()==cv::Point2f(82,40) && result.patch.points.size()==53);
    assert(image.at<unsigned char>(92,0)==0 && cv::norm(image,saved,cv::NORM_INF)==0);
    assert(machine.status().stage==RingPatchStage::InitialEntry); // 定位不切状态。
    cv::Mat mirrored;cv::flip(image,mirrored,1);
    const auto right=detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right});
    assert(right.reason==RingAPReason::Ready && right.features.p==cv::Point(77,40));
    assert(right.patch.boundary==RingSide::Left && right.patch.points.front()==cv::Point2f(29,92));
    auto half_pixel=image.clone();half_pixel.at<unsigned char>(92,130)=0;
    half_pixel.at<unsigned char>(66,105)=0;
    const auto half_left=detect(half_pixel,machine.status());
    cv::flip(half_pixel,mirrored,1);
    const auto half_right=detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right});
    assert(half_left.reason==RingAPReason::Ready && half_right.reason==half_left.reason);
    for(int value:{kRoadBlack,kRoadInvalid})
    {
        auto blocked=image.clone();blocked.at<unsigned char>(66,106)=value;
        const auto bad=detect(blocked,machine.status());
        assert(bad.reason==RingAPReason::PatchBlocked && bad.patch.points.empty());
    }
    auto missing=image.clone();cv::fillConvexPoly(missing,island,3,cv::Scalar(255));
    assert(detect(missing,machine.status()).reason==RingAPReason::NoP);
    auto plateau=missing.clone();
    const int edge[]={55,60,70,77,80,81,81,81,80,80,79,79,55,55};
    for(int i=0;i<14;++i)plateau.row(31+i).colRange(55,edge[i]+1).setTo(0);
    const auto flat=detect(plateau,machine.status());
    assert(flat.features.p.x==82 && flat.features.p.y>=36 && flat.features.p.y<=38);
    for(auto stage:{RingPatchStage::Normal,RingPatchStage::FirstSeen,RingPatchStage::FirstExit})
        assert(detect(image,{stage,RingSide::Left}).reason==RingAPReason::BadInput);
    assert(detect(image,{RingPatchStage::InitialEntry,RingSide::None}).reason==RingAPReason::BadInput);
    auto bad=l;bad.points[1].x+=5;
    assert(locate_ring_entry(image,start,bad,r,machine.status(),25).reason==RingAPReason::BadInput);
    cv::Mat enlarged;cv::resize(image,enlarged,{320,240},0,0,cv::INTER_NEAREST);
    const auto large=detect(enlarged,machine.status());
    assert(large.reason==RingAPReason::Ready && large.patch.points.front()==cv::Point2f(261,184));
    assert(cv::norm(large.features.p-cv::Point(164,80))<=2);
    std::cout<<"PASS: stage2 without A, outer near endpoint AND outer boundary, P patch, mirrored, black/unknown rejection and stage guards\n";
}
