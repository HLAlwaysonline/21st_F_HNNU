#include "vision_binary_capture.hpp"
#include "vision_lookahead.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

int main()
{
    using namespace vision;
    auto config=camera_debug_config(); config.auto_threshold=false; config.threshold=100;
    assert(adaptive_lookahead_config(config));
    cv::Mat gray(120,160,CV_8UC1,cv::Scalar(0));
    gray.colRange(40,121).setTo(200);
    const auto saved=gray.clone();
    cv::Mat binary; threshold_frame(gray,config,binary);
    const auto roi=processing_roi(gray.size(),config);
    const auto start=find_start_line(binary,config.bottom_skip,config.min_width);
    assert(start.valid && start.y==92 && start.left_x==40 && start.right_x==120);
    BorderTrace l,r; trace_borders(binary,start,l,r,roi.y);
    for(const auto* side:{&l,&r})
    {
        assert(!side->points.empty() && side->points.back().y==25);
        for(auto p:side->points) assert(p.y>=25 && p.y<=92);
    }
    const auto lp=process_border(l,binary.size()),rp=process_border(r,binary.size());
    const auto observed=make_road_trace(l,r,lp,rp,start,160,config,roi.y);
    CrossTracker tracker; CrossStraightPath cross; AdaptiveLookahead lookahead;
    const std::vector<BorderTurn> corners; const std::vector<CornerType> types;
    auto path=lookahead.select(binary,start,observed,tracker,cross,
        {l,lp,corners,types},{r,rp,corners,types},{},{},config,1,1000,roi.y);
    assert(path.result.valid && path.result.target_y>=43 && path.result.target_y<=61);
    assert(path.result.deviation_x2==0 && path.result.center_x2==160);
    cv::Mat overlay; cv::cvtColor(binary,overlay,cv::COLOR_GRAY2BGR);
    draw_guidance_path(overlay,l,r,observed,cross,path);
    const auto preview=overlay(roi);
    assert(preview.size()==cv::Size(160,68));
    assert(preview.at<cv::Vec3b>(path.result.target_y-25,80)==cv::Vec3b(255,0,255));
    assert(cv::norm(gray,saved,cv::NORM_INF)==0);
    std::cout<<"PASS: 160x120 acquisition coordinates, 25..92 crop, threshold -> trace -> guidance -> 160x68 preview\n";
}
