#include "../../vision/vision_ring_guidance.hpp"
#include "../../vision/vision_lookahead.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <cmath>
#include <iostream>

int main(int argc,char** argv)
{
    using namespace vision;
    assert(argc==2 || argc==3);
    const auto config=camera_debug_config();
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    RingGuidance tracker,blocked_entry,right_entry;
    CrossTracker cross_tracker;
    AdaptiveLookahead lookahead;
    GuidancePredictor predictor;
    unsigned count=0,entered[8]={},stage4_center=0,stage4_target=0;
    RingPatchStage previous=RingPatchStage::Normal;
    std::cout<<"frame,stage,reason,valid,source,target_x2,target_y,center\n";
    for(unsigned number=1;;++number)
    {
        cv::Mat image(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(image.data),19200);
        if(!input)break;
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto saved=image.clone();
        const auto seed=find_start_line(image,config.bottom_skip,config.min_width);
        BorderTrace l,r;trace_borders(image,seed,l,r,25);
        const auto timestamp=1+static_cast<std::uint64_t>(std::llround((number-1)*1000./30));
        const auto f=tracker.update(image,seed,l,r,H,inverse,config,number,timestamp,25,
            cross_tracker.phase()==CrossPhase::Normal);
        if(f.active())
        { cross_tracker={};lookahead={};predictor={}; }
        else
        {
            // 与实时循环相同的普通/十字选择顺序，不能仅验证孤立的圆环类。
            const auto lp=process_border(l,image.size()),rp=process_border(r,image.size());
            const auto lc=find_corner_candidates(calculate_border_turns(lp),true);
            const auto rc=find_corner_candidates(calculate_border_turns(rp),false);
            const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
            const auto observed=make_road_trace(l,r,lp,rp,seed,image.cols,config,25);
            CrossStraightPath cross;
            auto ordinary=lookahead.select(image,seed,observed,cross_tracker,cross,
                {l,lp,lc,lt},{r,rp,rc,rt},H,inverse,config,number,timestamp,25);
            auto selected=config;
            if(ordinary.result.target_y>=25 && ordinary.result.target_y<=seed.y)
                selected.lookahead=seed.y-ordinary.result.target_y;
            predictor.update(image,seed,cross,selected,ordinary,25);
        }
        const auto stage=f.ring.status.stage;
        if(stage!=previous)
        {
            assert(static_cast<unsigned>(stage)==(static_cast<unsigned>(previous)+1)%8);
            ++entered[static_cast<unsigned>(stage)];previous=stage;
        }
        const auto& path=f.guidance;
        if(f.active())
        {
            assert(f.ring.status.side==RingSide::Left);
            assert(path.result.frame==number && path.result.timestamp_ms==timestamp);
            assert(path.path_source!=PathSource::TrendPrediction);
            for(auto p:path.center)
            {
                const cv::Point pixel(cvRound(p.x),cvRound(p.y));
                assert(pixel.y>=25 && pixel.y<=seed.y && road_pixel_at(image,pixel.x,pixel.y)==kRoadWhite);
                assert(!vehicle_occluded(pixel.x,pixel.y,image.size()));
            }
            if(stage==RingPatchStage::EntryTurn)
            { stage4_center+=!path.center.empty();stage4_target+=path.result.valid; }
            if(stage==RingPatchStage::Leaving && path.result.valid)
                assert(path.result.source==PathSource::RightNormal);
            if(path.result.valid)
            {
                assert(path.result.target_found && path.result.source!=PathSource::None);
                assert(road_pixel_at(image,cvRound(path.result.center_x2*.5),path.result.target_y)==kRoadWhite);
            }
        }
        if(number==145)
        {
            assert(f.active() && stage==RingPatchStage::EntryTurn);
            assert(f.ring.blocked.x>=0 && f.ring.patch.points.empty());
            assert(path.result.valid && path.result.source==PathSource::EdgeMeeting);
            assert(std::abs(path.result.center_x2*.5-97)<.6 && path.result.target_y>70);
        }
        if(number==324)
        {
            assert(f.active() && stage==RingPatchStage::ExitApproach);
            assert(path.result.valid && path.result.source==PathSource::RightNormal);
            assert(std::abs(path.result.center_x2*.5-23.4378)<.6 && path.result.target_y==89);
        }
        assert(!blocked_entry.update(image,seed,l,r,H,inverse,config,number,timestamp,25,false).active());
        if(number<=100)
        {
            cv::Mat mirrored;cv::flip(image,mirrored,1);
            const auto ms=find_start_line(mirrored,config.bottom_skip,config.min_width);
            BorderTrace ml,mr;trace_borders(mirrored,ms,ml,mr,25);
            assert(!right_entry.update(mirrored,ms,ml,mr,H,inverse,config,number,timestamp,25).active());
        }
        if(number==145 || number==324)
        {
            cv::Mat overlay;cv::cvtColor(image,overlay,cv::COLOR_GRAY2BGR);
            draw_ring_guidance(overlay,f);
            assert(cv::norm(image,saved,cv::NORM_INF)==0);
            if(path.result.valid)
                assert(overlay.at<cv::Vec3b>(path.result.target_y,cvRound(path.result.center_x2*.5))==cv::Vec3b(255,100,0));
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        std::cout<<number<<','<<static_cast<unsigned>(stage)<<','<<static_cast<unsigned>(f.ring.reason)<<','
            <<path.result.valid<<','<<static_cast<unsigned>(path.result.source)<<','
            <<path.result.center_x2<<','<<path.result.target_y<<',';
        for(auto p:path.center)std::cout<<p.x<<':'<<p.y<<';';
        std::cout<<'\n';++count;
    }
    assert(count==456 && previous==RingPatchStage::Leaving);
    for(unsigned stage=1;stage<=7;++stage)assert(entered[stage]==1);
    assert(stage4_center==23 && stage4_target==18);
    if(argc==3)
    {
        tracker.reset();std::ifstream cross(argv[2],std::ios::binary);assert(cross);
        unsigned frames=0;
        for(;;)
        {
            cv::Mat image(120,160,CV_8UC1);cross.read(reinterpret_cast<char*>(image.data),19200);if(!cross)break;
            image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
            const auto seed=find_start_line(image,config.bottom_skip,config.min_width);
            BorderTrace l,r;trace_borders(image,seed,l,r,25);++frames;
            assert(!tracker.update(image,seed,l,r,H,inverse,config,frames,frames*93,25).active());
        }
        assert(frames==162);
    }
    tracker.reset();
    cv::Mat unknown(120,160,CV_8UC1,cv::Scalar(kRoadInvalid));
    assert(!tracker.update(unknown,{}, {},{},H,inverse,config,1,1,25).active());
    std::cerr<<"PASS: live ring module, full 456-frame left replay, stage4/6 targets, right-side exit lock, cross-entry gate, right-entry refusal, input immutable and reset\n";
}
