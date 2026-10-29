#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <iostream>

int main(int argc,char** argv)
{
    using namespace vision;
    static_assert(static_cast<unsigned>(RingPatchStage::InitialEntry)==3,"entry patch is stage 3");
    assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);
    assert(input);
    const auto frame=[&](int index) {
        cv::Mat binary(120,160,CV_8UC1);
        input.seekg((index-1)*19200);
        input.read(reinterpret_cast<char*>(binary.data),19200);assert(input);
        return binary;
    };
    // 历史526帧录像F147，保留单帧V定位与中点补线的独立几何回归。
    const auto image=frame(147), saved=image.clone();
    const auto detect=[](const cv::Mat& b,const RingPatchStatus& status,
                         cv::Point previous_v=cv::Point(-1,-1)) {
        const auto start=find_start_line(b,b.cols==160?27:55,b.cols==160?6:12);
        BorderTrace l,r;trace_borders(b,start,l,r,b.cols==160?25:50);
        return locate_ring_entry(b,start,l,r,status,b.cols==160?25:50,{},previous_v);
    };
    RingPatchMachine machine;
    assert(machine.start(RingSide::Left) && machine.advance(RingPatchStage::FirstSeen) &&
        machine.advance(RingPatchStage::InitialEntry));
    const auto start=find_start_line(image,27,6);
    BorderTrace l,r;trace_borders(image,start,l,r,25);
    assert(locate_ring_ap(image,start,l,r,RingSide::Left,25).reason==RingAPReason::NoA);
    const auto result=detect(image,machine.status());
    std::cout<<"F147 "<<ring_ap_reason_name(result.reason)<<" V="<<result.features.entry_v<<std::endl;
    assert(result.reason==RingAPReason::Ready && result.features.a==cv::Point(-1,-1));
    assert(result.features.p==cv::Point(-1,-1) && result.features.entry_v==cv::Point(73,43));
    assert(result.features.inner_v==cv::Point(-1,-1)); // 入环V不能冒充后半环内V。
    assert(result.patch.boundary==RingSide::Right && result.patch.points.front()==cv::Point2f(137,92));
    assert(result.patch.points.back()==cv::Point2f(73,43) && result.patch.points.size()==50);
    assert(cv::norm(image,saved,cv::NORM_INF)==0);
    assert(machine.status().stage==RingPatchStage::InitialEntry);
    cv::Mat mirrored;cv::flip(image,mirrored,1);
    const auto right=detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right});
    assert(right.reason==RingAPReason::Ready && right.features.entry_v==cv::Point(86,43));
    assert(right.patch.boundary==RingSide::Left && right.patch.points.front()==cv::Point2f(22,92));
    // M-V是虚拟分隔线，可跨黑像素；其有效中线由独立白路面检查决定。
    auto crossing=image.clone();crossing.at<unsigned char>(68,106)=kRoadBlack;
    const auto crossing_saved=crossing.clone();
    const auto crossed=detect(crossing,machine.status(),result.features.entry_v);
    assert(crossed.reason==RingAPReason::Ready && !crossed.patch.points.empty());
    assert(crossed.patch.points.front()==cv::Point2f(137,92));
    assert(crossed.patch.points.back()==cv::Point2f(73,43));
    cv::flip(crossing,mirrored,1);
    assert(detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right},right.features.entry_v).reason==RingAPReason::Ready);
    assert(cv::norm(crossing,crossing_saved,cv::NORM_INF)==0);
    // 当前V支撑出现Unknown时，不能用上一帧V生成补线或当作V离场。
    auto unknown=image.clone();unknown.at<unsigned char>(43,72)=kRoadInvalid;
    const auto unknown_saved=unknown.clone();
    const auto bad_support=detect(unknown,machine.status(),result.features.entry_v);
    assert(bad_support.reason==RingAPReason::BadInput && bad_support.patch.points.empty());
    assert(bad_support.features.entry_v==cv::Point(-1,-1));
    cv::flip(unknown,mirrored,1);
    const auto bad_mirrored=detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right},right.features.entry_v);
    assert(bad_mirrored.reason==RingAPReason::BadInput && bad_mirrored.patch.points.empty());
    assert(cv::norm(unknown,unknown_saved,cv::NORM_INF)==0);
    auto near=image.clone();near.at<unsigned char>(92,115)=0;
    const auto half=detect(near,machine.status());cv::flip(near,mirrored,1);
    const auto half_mirror=detect(mirrored,{RingPatchStage::InitialEntry,RingSide::Right});
    assert(half.reason==RingAPReason::Ready && half_mirror.reason==half.reason);
    assert(half.patch.points.front()==cv::Point2f(136.5f,92));
    assert(half_mirror.patch.points.front()==cv::Point2f(22.5f,92));
    // F118有真实P但没有V，不允许靠P替代所需V。
    assert(detect(frame(118),machine.status()).reason==RingAPReason::NoV);
    for(auto stage:{RingPatchStage::Normal,RingPatchStage::Discover,RingPatchStage::FirstSeen,
                   RingPatchStage::Inside,RingPatchStage::InnerExit,RingPatchStage::Leaving})
        assert(detect(image,{stage,RingSide::Left}).reason==RingAPReason::BadInput);
    assert(detect(image,{RingPatchStage::InitialEntry,RingSide::None}).reason==RingAPReason::BadInput);
    auto bad=l;bad.points[1].x+=5;
    assert(locate_ring_entry(image,start,bad,r,machine.status(),25).reason==RingAPReason::BadInput);
    cv::Mat enlarged;cv::resize(image,enlarged,{320,240},0,0,cv::INTER_NEAREST);
    const auto large=detect(enlarged,machine.status());
    assert(large.reason==RingAPReason::Ready && large.patch.points.front()==cv::Point2f(275,184));
    assert(cv::norm(large.features.entry_v-cv::Point(146,86))<=3);
    std::cout<<"PASS: stage3 outer midpoint -> human entry V, independent IV, no P fallback, mirror, virtual black crossing, unknown support and stage guards\n";
}
