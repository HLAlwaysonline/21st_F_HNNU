#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>

namespace
{
using namespace vision;
struct Output { StartLine start; CrossStraightPath cross; GuidancePath path; };
Output run(const cv::Mat& image, CrossTracker& tracker, std::uint64_t frame, int target=55)
{
    auto config=camera_debug_config(); config.lookahead=92-target;
    Output out;
    out.start=find_start_line(image,config.bottom_skip,config.min_width);
    BorderTrace left,right; trace_borders(image,out.start,left,right,25);
    const auto lp=process_border(left,image.size()),rp=process_border(right,image.size());
    const auto lc=find_corner_candidates(calculate_border_turns(lp),true);
    const auto rc=find_corner_candidates(calculate_border_turns(rp),false);
    const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
    const auto observed=make_road_trace(left,right,lp,rp,out.start,160,config,25);
    out.cross=tracker.update(image,out.start,lp,rp,observed,
        cross_entry_corner(lp,lc,lt),cross_entry_corner(rp,rc,rt),
        config,RingPhase::Normal,frame,1000+frame*11,25);
    out.path=select_guidance_path(image,out.start,observed,out.cross,
        {left,lp,lc,lt},{right,rp,rc,rt},{},{},config,frame,1000+frame*11,25);
    return out;
}
cv::Mat scene(int offset,float heading,bool entered)
{
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    for(int y=25;y<120;++y) {
        const float dy=92-y;
        const int l=std::lround(80+offset+heading*dy-(40-.35f*dy));
        const int r=std::lround(80+offset+heading*dy+(40-.35f*dy));
        if(l<=159 && r>=0) image.row(y).colRange(std::max(0,l),std::min(159,r)+1).setTo(255);
    }
    image.rowRange(51,69).setTo(255);
    if(entered) image.rowRange(69,120).setTo(255);
    return image;
}
void check_center(const cv::Mat& image,const GuidancePath& path)
{
    assert(path.result.valid && !path.center.empty() && path.result.target_y==55);
    for(const auto p:path.center) {
        const cv::Point pixel(std::lround(p.x),std::lround(p.y));
        assert(pixel.y>=25 && pixel.y<=92 && !vehicle_occluded(pixel.x,pixel.y,image.size()));
        assert(image.at<unsigned char>(pixel)==kRoadWhite);
    }
}
}
int main()
{
    using namespace vision;
    // 画框相遇连接只在前瞻之后碰黑，不应丢弃本帧已通过白区检查的近端前缀。
    cv::Mat bend(120,160,CV_8UC1,cv::Scalar(0));
    cv::fillPoly(bend,std::vector<std::vector<cv::Point>>{{
        {0,119},{0,66},{58,66},{63,44},{74,35},{98,29},
        {110,31},{96,39},{97,44},{108,66},{159,66},{159,119}}},cv::Scalar(255));
    const auto saved=bend.clone();
    CrossTracker ordinary;
    const auto prefix=run(bend,ordinary,1);
    std::cout<<"prefix="<<prefix.path.reason<<" rows="<<prefix.path.center.size()<<std::endl;
    check_center(bend,prefix.path);
    assert(prefix.path.center.back().y>29 && prefix.path.result.source==PathSource::EdgeMeeting);
    CrossTracker far_target;
    assert(!run(bend,far_target,1,40).path.result.valid);
    assert(cv::norm(bend,saved,cv::NORM_INF)==0);
    // 连续四角→下角离场→左右偏移：上角仍在，延伸线出画时只裁到当前可见白段。
    for(int sign:{-1,1}) for(float angle:{0.f,-sign*.35f}) {
        CrossTracker tracker;
        assert(run(scene(0,0,false),tracker,1).cross.phase==CrossPhase::FourCorners);
        std::uint64_t frame=1;
        for(int i=1;i<=10;++i) run(scene(0,angle*i/10,true),tracker,++frame);
        Output shifted;
        for(int offset=0;offset<=44;++offset) shifted=run(scene(sign*offset,angle,true),tracker,++frame);
        const auto image=scene(sign*44,angle,true);
        std::cout<<"offset="<<sign*44<<" angle="<<angle<<" cross="<<cross_reason_name(shifted.cross.reason)<<std::endl;
        check_center(image,shifted.path);
        assert(shifted.cross.phase==CrossPhase::UpperContinuation &&
               shifted.cross.reason==CrossReason::UpperExtension &&
               shifted.path.result.source==PathSource::CrossStraight);
        assert(!shifted.path.result.left_visible && !shifted.path.result.right_visible);
        for(int bad:{kRoadBlack,kRoadInvalid}) {
            auto guarded=tracker; auto blocked=image.clone(); blocked.row(70).setTo(bad);
            assert(!run(blocked,guarded,frame+1).path.result.valid);
        }
        CrossTracker cold;
        assert(run(image,cold,1).path.result.source!=PathSource::CrossStraight);
    }
    std::cout<<"PASS: clipped cross continuation and current-frame white prefix, with black/cold-start guards\n";
}
