#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

int main()
{
    using namespace vision;
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    image.colRange(40,121).setTo(255);
    const auto config=camera_debug_config();
    assert(kCameraWidth==160 && kCameraHeight==120 && kCameraFps==90 && kStreamFps==30);
    assert(vehicle_occluded(70,90,image.size()) && vehicle_occluded(90,119,image.size()));
    assert(!vehicle_occluded(69,90,image.size()) && !vehicle_occluded(91,119,image.size()));
    for (const unsigned fps : {60u,90u,91u,120u,180u})
    {
        StreamCadence cadence; int sent=0;
        for (unsigned i=0;i<fps;++i) sent += cadence.due(i*1000000000ULL/fps);
        assert(sent==30);
    }
    StreamCadence stalled;
    assert(stalled.due(0) && stalled.due(1000000000ULL) && !stalled.due(1000000001ULL));
    VisionResult deviation; deviation.deviation_x2=20;
    assert(control_deviation_px(deviation)==20.0); // 原生10px=旧标尺20px，不调PD。
    const auto seed=find_start_line(image,config.bottom_skip,config.min_width);
    assert(seed.valid && seed.y==92 && seed.left_x==40 && seed.right_x==120);
    BorderTrace l,r; trace_borders(image,seed,l,r,25);
    const auto lp=process_border(l,image.size()),rp=process_border(r,image.size());
    const auto pair=make_road_trace(l,r,lp,rp,seed,160,config,25);
    const std::vector<BorderTurn> no_corners;
    const std::vector<CornerType> no_types;
    const auto selected=select_guidance_path(image,seed,pair,{},
        {l,lp,no_corners,no_types},{r,rp,no_corners,no_types},{},{},config,1,1000,25);
    assert(selected.result.valid && selected.result.target_y==65);
    assert(selected.result.deviation_x2==0 && !selected.center.empty());
    assert(selected.center.back().y==25);
    cv::Mat crossing(120,160,CV_8UC1,cv::Scalar(0));
    for (int y=25;y<120;++y)
    {
        const int half=static_cast<int>(std::lround(40-0.35*(94.5-y)));
        crossing.row(y).colRange(80-half,81+half).setTo(255);
    }
    crossing.rowRange(52,71).setTo(255);
    const auto cross_seed=find_start_line(crossing,27,6);
    trace_borders(crossing,cross_seed,l,r,25);
    const auto clp=process_border(l,crossing.size()),crp=process_border(r,crossing.size());
    const auto lc=find_corner_candidates(calculate_border_turns(clp),true);
    const auto rc=find_corner_candidates(calculate_border_turns(crp),false);
    const auto lt=classify_corners(clp,lc),rt=classify_corners(crp,rc);
    CrossTracker tracker;
    const auto cross=tracker.update(crossing,cross_seed,clp,crp,
        cross_entry_corner(clp,lc,lt),cross_entry_corner(crp,rc,rt),config,RingPhase::Normal,2,1033,25);
    std::cout<<"native cross: "<<cross_reason_name(cross.reason)<<'\n';
    assert(cross.reason==CrossReason::Ready);
    const auto cross_path=select_guidance_path(crossing,cross_seed,{},cross,
        {l,clp,lc,lt},{r,crp,rc,rt},{},{},config,2,1033,25);
    assert(cross_path.result.valid && cross_path.result.target_y==65);
    assert(cross_path.result.source==PathSource::CrossStraight);
    // 原生单边/画框连接走同一正式入口，保留穿黑与十字等待保护。
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,image.size());
    assert(!H.empty());
    cv::Mat bend(120,160,CV_8UC1,cv::Scalar(0));
    const std::vector<cv::Point> polygon{{48,92},{66,73},{76,65},{83,61},
        {98,55},{109,53},{117,53},{125,53},{138,55},{159,61},{159,92}};
    cv::fillPoly(bend,std::vector<std::vector<cv::Point>>{polygon},cv::Scalar(255));
    const auto run=[&](const cv::Mat& binary, bool wait=false) {
        const auto seed=find_start_line(binary,27,6);
        BorderTrace l,r; trace_borders(binary,seed,l,r,25);
        const auto lp=process_border(l,binary.size()),rp=process_border(r,binary.size());
        const auto lc=find_corner_candidates(calculate_border_turns(lp),true);
        const auto rc=find_corner_candidates(calculate_border_turns(rp),false);
        const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
        const auto pair=make_road_trace(l,r,lp,rp,seed,160,config,25);
        CrossStraightPath cross;
        if(wait) { cross.candidate=true; cross.entry_y=75; cross.reason=CrossReason::NoUpper; }
        return select_guidance_path(binary,seed,pair,cross,{l,lp,lc,lt},{r,rp,rc,rt},
            H,H.inv(),config,3,1066,25);
    };
    const auto connected=run(bend);
    assert(connected.result.valid && connected.result.source==PathSource::EdgeMeeting);
    assert(!run(bend,true).result.valid);
    auto blocked=bend.clone(); blocked(cv::Rect(115,64,25,3)).setTo(0);
    assert(!run(blocked).result.valid);
    std::cout<<"PASS: native160 seed, complete center and fixed65 target\n";
}
