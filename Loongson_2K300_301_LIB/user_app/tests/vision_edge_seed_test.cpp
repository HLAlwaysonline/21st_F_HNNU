#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

int main()
{
    using namespace vision;
    enum class Fault { None, NoMeeting, InvalidSample, CrossWait };
    struct Sample { StartLine seed; BorderTrace left,right; GuidancePath path; };
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    const auto run=[&](const cv::Mat& binary, int target=65, Fault fault=Fault::None, bool no_H=false) {
        Sample sample;
        auto config=camera_debug_config(); config.lookahead=92-target;
        auto& seed=sample.seed; auto& left=sample.left; auto& right=sample.right;
        seed=find_start_line(binary,config.bottom_skip,config.min_width);
        trace_borders(binary,seed,left,right,25);
        if(fault==Fault::NoMeeting) right.stop_reason=BorderStopReason::StepLimit;
        if(fault==Fault::InvalidSample) ++right.invalid_samples;
        const auto lp=process_border(left,binary.size()),rp=process_border(right,binary.size());
        const auto lc=find_corner_candidates(calculate_border_turns(lp),true);
        const auto rc=find_corner_candidates(calculate_border_turns(rp),false);
        const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
        const auto trace=make_road_trace(left,right,lp,rp,seed,160,config,25);
        CrossTracker tracker;
        auto cross=tracker.update(binary,seed,lp,rp,trace,
            cross_entry_corner(lp,lc,lt),cross_entry_corner(rp,rc,rt),config,RingPhase::Normal,1,1000,25);
        if(fault==Fault::CrossWait) {
            cross.candidate=true; cross.entry_y=75; cross.reason=CrossReason::NoUpper;
        }
        sample.path=select_guidance_path(binary,seed,trace,cross,
            {left,lp,lc,lt},{right,rp,rc,rt},no_H?cv::Mat():H,no_H?cv::Mat():H.inv(),config,1,1000,25);
        return sample;
    };
    const auto check=[&](const cv::Mat& binary, const Sample& sample) {
        const auto& path=sample.path;
        std::cout<<"seed="<<sample.seed.left_x<<','<<sample.seed.right_x
            <<" stop="<<int(sample.left.stop_reason)<<','<<int(sample.right.stop_reason)
            <<" ends="<<sample.left.points.back()<<'/'<<sample.right.points.back()
            <<" tail="<<(path.center.empty()?cv::Point2f(-1,-1):path.center.back())
            <<" center="<<path.center.size()<<" reason="<<path.reason<<std::endl;
        assert(path.result.valid && path.result.source==PathSource::EdgeMeeting);
        assert(!path.result.left_visible && !path.result.right_visible && path.result.road_width==0);
        assert(path.result.frame==1 && path.result.timestamp_ms==1000 && path.result.target_y==65);
        const cv::Point2f from((sample.seed.left_x+sample.seed.right_x)*0.5f,sample.seed.y);
        const auto end=(cv::Point2f(sample.left.points.back())+cv::Point2f(sample.right.points.back()))*0.5f;
        for(std::size_t i=0;i<path.center.size();++i) {
            const auto p=path.center[i]; const int x=static_cast<int>(std::lround(p.x)),y=p.y;
            assert(std::abs(p.x-(from.x+(from.y-p.y)/(from.y-end.y)*(end.x-from.x)))<1e-4f);
            assert(binary.at<unsigned char>(y,x)==255 && !vehicle_occluded(x,y,binary.size()));
            if(i) assert(path.center[i-1].y==p.y+1);
        }
    };
    const auto image=[](const std::vector<cv::Point>& polygon) {
        cv::Mat binary(120,160,CV_8UC1,cv::Scalar(0));
        cv::fillPoly(binary,std::vector<std::vector<cv::Point>>{polygon},cv::Scalar(255));
        return binary;
    };
    const auto binary=image({{80,92},{96,65},{122,55},{140,56},{159,60},{159,92}});
    const auto saved=binary.clone();
    const auto base=run(binary); check(binary,base);
    assert(base.seed.left_x==80 && base.seed.right_x==159 && base.path.center.front().x==119.5f);
    assert(base.path.center.front().y==92 && base.path.center.back().y==55);
    assert(run(binary,65,Fault::None,true).path.result.valid); // 两点补线不依赖地面标定。
    for(int y:{60,70,85}) {
        const auto moved=run(binary,y).path;
        assert(moved.result.valid && moved.result.target_y==y && moved.center==base.path.center);
    }
    assert(!run(binary,50).path.result.valid); // 不把前瞻移近来掩盖缺失。
    assert(!run(binary,65,Fault::NoMeeting).path.result.valid);
    assert(!run(binary,65,Fault::InvalidSample).path.result.valid);
    assert(!run(binary,65,Fault::CrossWait).path.result.valid);
    for(int bad:{kRoadBlack,kRoadInvalid}) {
        auto blocked=binary.clone(); blocked(cv::Rect(121,69,6,3)).setTo(bad);
        assert(!run(blocked).path.result.valid); // 边线仍相遇，但中间直线不能穿黑/无效区。
    }
    assert(cv::norm(binary,saved,cv::NORM_INF)==0);
    cv::Mat mirror;cv::flip(binary,mirror,1);
    const auto mirrored=run(mirror);check(mirror,mirrored);
    assert(std::abs(base.path.result.center_x2+mirrored.path.result.center_x2-318)<=2);
    const auto at_edge=image({{74,92},{130,70},{158,51},{159,50},{159,92}});
    const auto edge=run(at_edge);check(at_edge,edge);
    assert(edge.path.center.back().x>158); // 相邻端点中点四舍五入落在画框上。
    assert(!run(at_edge,static_cast<int>(edge.path.center.back().y)).path.result.valid);
    const auto occluded=image({{0,92},{0,70},{70,40},{100,40},{159,70},{159,92}});
    const auto clipped=run(occluded);check(occluded,clipped);
    assert(clipped.path.center.front().y==89); // 仅裁近端车头遮挡，不改白。
    const auto curved=image({{44,92},{42,80},{52,65},{68,50},{66,30},{90,30},
        {90,50},{96,60},{110,70},{150,80},{159,80},{159,92}});
    check(curved,run(curved));
    std::cout<<"PASS: seed-to-meeting bridge, mirror, frame endpoint, manual target and guards\n";
}
