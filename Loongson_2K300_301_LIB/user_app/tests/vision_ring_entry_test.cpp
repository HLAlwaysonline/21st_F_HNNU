#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <iostream>

int main(int argc,char** argv)
{
    using namespace vision;
    assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);
    assert(input);
    const auto frame=[&](int index) {
        cv::Mat binary(120,160,CV_8UC1);
        input.seekg((index-1)*19200);
        input.read(reinterpret_cast<char*>(binary.data),19200);assert(input);
        return binary;
    };
    // 与用户红V和虚线截图逐像素匹配的F147，不使用上方黑支路的旧P。
    const auto image=frame(147), saved=image.clone();
    const auto detect=[](const cv::Mat& b,const RingPatchStatus& status) {
        const auto start=find_start_line(b,b.cols==160?27:55,b.cols==160?6:12);
        BorderTrace l,r;trace_borders(b,start,l,r,b.cols==160?25:50);
        return locate_ring_entry(b,start,l,r,status,b.cols==160?25:50);
    };
    RingPatchMachine machine;
    assert(machine.start(RingSide::Left) && machine.advance(RingPatchStage::InitialEntry));
    const auto start=find_start_line(image,27,6);
    BorderTrace l,r;trace_borders(image,start,l,r,25);
    assert(locate_ring_ap(image,start,l,r,RingSide::Left,25).reason==RingAPReason::NoA);
    const auto result=detect(image,machine.status());
    std::cout<<"F147 "<<ring_ap_reason_name(result.reason)<<" V="<<result.features.inner_v<<std::endl;
    assert(result.reason==RingAPReason::Ready && result.features.a==cv::Point(-1,-1));
    assert(result.features.p==cv::Point(-1,-1) && result.features.inner_v==cv::Point(73,43));
    assert(result.patch.boundary==RingSide::Right && result.patch.points.front()==cv::Point2f(115,92));
    assert(result.patch.points.back()==cv::Point2f(73,43) && result.patch.points.size()==50);
    assert(cv::norm(image,saved,cv::NORM_INF)==0);
    assert(machine.status().stage==RingPatchStage::InitialEntry);
    cv::Mat mirrored;cv::flip(image,mirrored,1);
    const auto right=detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right});
    assert(right.reason==RingAPReason::Ready && right.features.inner_v==cv::Point(86,43));
    assert(right.patch.boundary==RingSide::Left && right.patch.points.front()==cv::Point2f(44,92));
    for(int value:{kRoadBlack,kRoadInvalid})
    {
        auto blocked=image.clone();blocked.at<unsigned char>(68,94)=value;
        const auto bad=detect(blocked,machine.status());
        assert(bad.reason==RingAPReason::PatchBlocked && bad.patch.points.empty());
        cv::flip(blocked,mirrored,1);
        assert(detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right}).reason==bad.reason);
    }
    auto near=image.clone();near.at<unsigned char>(92,115)=0;
    const auto half=detect(near,machine.status());cv::flip(near,mirrored,1);
    assert(half.reason==RingAPReason::Ready &&
        detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right}).reason==half.reason);
    // F118有真实P但没有V，不允许靠P替代所需V。
    assert(detect(frame(118),machine.status()).reason==RingAPReason::NoV);
    for(auto stage:{RingPatchStage::Normal,RingPatchStage::FirstSeen,RingPatchStage::FirstExit})
        assert(detect(image,{stage,RingSide::Left}).reason==RingAPReason::BadInput);
    assert(detect(image,{RingPatchStage::InitialEntry,RingSide::None}).reason==RingAPReason::BadInput);
    auto bad=l;bad.points[1].x+=5;
    assert(locate_ring_entry(image,start,bad,r,machine.status(),25).reason==RingAPReason::BadInput);
    cv::Mat enlarged;cv::resize(image,enlarged,{320,240},0,0,cv::INTER_NEAREST);
    const auto large=detect(enlarged,machine.status());
    assert(large.reason==RingAPReason::Ready && large.patch.points.front()==cv::Point2f(231,184));
    assert(cv::norm(large.features.inner_v-cv::Point(146,86))<=3);
    std::cout<<"PASS: stage2 outer seed -> human inner V, no P fallback, mirror, black/unknown rejection and stage guards\n";
}
