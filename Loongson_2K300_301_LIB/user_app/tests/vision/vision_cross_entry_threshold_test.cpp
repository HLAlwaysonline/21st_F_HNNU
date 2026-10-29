#include "vision_lookahead.hpp"
#include "vision_binary_capture.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

// 同源1196帧原始二值记录：既检查斜入下角，也检查已确认出口不能跳到旁侧白段。
int main(int argc, char** argv)
{
    using namespace vision;
    if (argc != 2) return 2;
    std::ifstream input(argv[1], std::ios::binary);
    if (!input) return 2;
    const auto H = make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;
    assert(cv::invert(H, inverse));
    auto config = camera_debug_config();
    config.lookahead = 37;
    CrossTracker tracker;
    AdaptiveLookahead adaptive;
    GuidancePredictor predictor;
    unsigned frames = 0;
    cv::Point2f confirmed_left, confirmed_right;
    for (unsigned frame = 1;; ++frame)
    {
        cv::Mat binary(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(binary.data),19200);
        if (!input) { assert(input.gcount() == 0); break; }
        const auto roi = processing_roi(binary.size(),config);
        binary.rowRange(0,roi.y).setTo(0);
        binary.rowRange(roi.br().y,binary.rows).setTo(0);
        const auto start = find_start_line(binary,config.bottom_skip,config.min_width);
        BorderTrace l,r;
        trace_borders(binary,start,l,r,roi.y);
        const auto lp = process_border(l,binary.size()), rp = process_border(r,binary.size());
        const auto lc = find_corner_candidates(calculate_border_turns(lp),true);
        const auto rc = find_corner_candidates(calculate_border_turns(rp),false);
        const auto lt = classify_corners(lp,lc), rt = classify_corners(rp,rc);
        const auto observed = make_road_trace(l,r,lp,rp,start,160,config,roi.y);
        CrossStraightPath cross;
        const auto timestamp = 1000 + std::llround((frame-1)*1000/9.77);
        auto path = adaptive.select(binary,start,observed,tracker,cross,
            {l,lp,lc,lt},{r,rp,rc,rt},H,inverse,config,frame,
            timestamp,roi.y);
        auto selected = config;
        selected.lookahead = start.y-path.result.target_y;
        predictor.update(binary,start,cross,selected,path,roi.y);
        if (frame == 283)
        {
            assert(cross.reason == CrossReason::Ready);
            confirmed_left = cross.corners.upper_left;
            confirmed_right = cross.corners.upper_right;
        }
        if (frame == 288 || frame == 289 || frame == 296)
        {
            // 单改55度曾把上角从约(63,40)/(92,42)跳到(125,44)/(145,43)。
            if (cross.reason == CrossReason::Ready || cross.reason == CrossReason::UpperExtension)
            {
                assert(cv::norm(cross.corners.upper_left-confirmed_left) <= 32);
                assert(cv::norm(cross.corners.upper_right-confirmed_right) <= 32);
            }
        }
        if (frame == 247 || frame == 382 || frame == 385 || frame == 939)
        {
            CrossTracker cold_start;
            const auto entry = cold_start.update(binary,start,lp,rp,observed,
                cross_entry_corner(lp,lc,lt),cross_entry_corner(rp,rc,rt),config,
                RingPhase::Normal,1,1000,roi.y);
            const auto entry_path = select_guidance_path(binary,start,observed,entry,
                {l,lp,lc,lt},{r,rp,rc,rt},H,inverse,config,1,1000,roi.y);
            assert(entry.reason == CrossReason::Ready && entry_path.result.valid);
        }
        if (frame == 342 || frame == 346 || frame == 347 || frame == 348)
            assert(path.result.valid && path.result.source == PathSource::CrossStraight);
        if (frame >= 837 && frame <= 839)
            assert(path.result.valid); // 不完整的55度候选不能新增十字等待。
        for (const auto p : path.center)
        {
            const cv::Point pixel(std::lround(p.x),std::lround(p.y));
            assert(road_pixel_at(binary,pixel.x,pixel.y) == kRoadWhite);
            assert(!vehicle_occluded(pixel.x,pixel.y,binary.size()));
        }
        ++frames;
    }
    assert(frames == 1196);
    std::cout << "PASS: 1196-frame slanted entry, confirmed exit identity and current white path\n";
}
