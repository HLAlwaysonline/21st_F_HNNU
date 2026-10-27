#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <limits>
#include <iostream>

int main()
{
    using namespace vision;
    const cv::Mat white(120,160,CV_8UC1,cv::Scalar(255));
    const cv::Mat H=cv::Mat::eye(3,3,CV_64F);
    const std::vector<cv::Point2f> bend{{120,80},{80,80},{80,40}};
    const auto t=sample_ring_arc_target(white,bend,H,50);
    assert(t.reason==RingArcReason::Ready && cv::norm(t.point-cv::Point2f(80,70))<1e-4);
    for(double scale:{-1.0,1e-12,1e12})
    {
        const auto scaled=sample_ring_arc_target(white,bend,H*scale,50);
        assert(scaled.reason==RingArcReason::Ready && cv::norm(scaled.point-t.point)<1e-4);
    }
    // 路径弧长为50，不能用距起点的欧氏半径代替；不要求经过55行。
    assert(std::abs(cv::norm(t.point-bend.front())-50)>1);
    assert(sample_ring_arc_target(white,bend,H,81).reason==RingArcReason::TooShort);
    for(int value:{kRoadBlack,kRoadInvalid})
    {
        auto blocked=white.clone();blocked.at<uchar>(80,100)=value;
        assert(sample_ring_arc_target(blocked,bend,H,50).reason==RingArcReason::Blocked);
        blocked=white.clone();blocked.at<uchar>(75,79)=value; // 中线旁一像素也须白。
        assert(sample_ring_arc_target(blocked,bend,H,50).reason==RingArcReason::Blocked);
    }
    const std::vector<cv::Point2f> occluded{{110,95},{80,95},{40,95}};
    assert(sample_ring_arc_target(white,occluded,H,40).reason==RingArcReason::Blocked);
    for(float distance:{0.0f,-1.0f,std::numeric_limits<float>::quiet_NaN()})
        assert(sample_ring_arc_target(white,bend,H,distance).reason==RingArcReason::BadInput);
    assert(sample_ring_arc_target(white,{},H,50).reason==RingArcReason::BadInput);
    assert(sample_ring_arc_target(white,bend,cv::Mat::zeros(3,3,CV_64F),50).reason==RingArcReason::BadInput);
    auto invalid=bend;invalid[1].x=std::numeric_limits<float>::infinity();
    assert(sample_ring_arc_target(white,invalid,H,50).reason==RingArcReason::BadInput);
    const std::vector<cv::Point2f> horizontal{{120,80},{80,80},{40,80}};
    assert(sample_ring_arc_target(white,horizontal,H,30).reason==RingArcReason::Ready);
    const cv::Mat mirror=(cv::Mat_<double>(3,3)<<-1,0,159,0,1,0,0,0,1);
    auto mirrored=bend;for(auto& p:mirrored)p.x=159-p.x;
    const auto mt=sample_ring_arc_target(white,mirrored,mirror,50);
    assert(mt.reason==RingArcReason::Ready && cv::norm(mt.point-cv::Point2f(79,70))<1e-4);
    // 映射包含透视分母时，按地面长度插值，再投回图像。
    const cv::Mat perspective=(cv::Mat_<double>(3,3)<<1,0,0,0,1,0,0,.001,1);
    const auto pt=sample_ring_arc_target(white,bend,perspective,50);
    assert(pt.reason==RingArcReason::Ready);
    std::vector<cv::Point2f> ground;
    cv::perspectiveTransform(std::vector<cv::Point2f>{bend[0],bend[1],pt.point},ground,perspective);
    assert(std::abs(cv::norm(ground[1]-ground[0])+cv::norm(ground[2]-ground[1])-50)<1e-3);
    std::cout<<"PASS: true ground arc interpolation, horizontal/bent paths, perspective and mirror, short/black/unknown/occluded input rejection\n";
}
