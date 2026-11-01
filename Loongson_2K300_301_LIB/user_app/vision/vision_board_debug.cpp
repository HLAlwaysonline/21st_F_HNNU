#include "vision_board_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace vision {
namespace {
float center(const cv::Rect& r) { return r.x+(r.width-1)*0.5f; }
bool opposite(const cv::Rect& r,BoardDirection d,int pixels) {
    return d==BoardDirection::Left ? center(r)>=79.5f+pixels : center(r)<=79.5f-pixels;
}
cv::Rect clipped_base(const cv::Mat& image,const cv::Rect& previous,BoardDirection d,int side,bool& ambiguous) {
    // 只续接已确认、已到近端的同一底座；禁止用历史框假装本帧测量。
    cv::Mat black;cv::compare(image.rowRange(25,90),0,black,cv::CMP_EQ);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(black,contours,cv::RETR_LIST,cv::CHAIN_APPROX_SIMPLE);
    cv::Rect found;int best=0,second=0;
    for(const auto& contour:contours) {
        auto b=cv::boundingRect(contour);b.y+=25;
        if(b.br().y!=90 || b.x<=1 || b.br().x>=159 || b.width<3 || b.width>45 ||
            b.height>25 || b.y<previous.y-1 || !opposite(b,d,side))continue;
        if(cv::norm(cv::Point2f(center(b),b.y)-cv::Point2f(center(previous),previous.y))>14 ||
            (b & previous).area()<std::min(b.area(),previous.area())*0.2)continue;
        const int overlap=(b & previous).area();
        if(overlap>best) {second=best;best=overlap;found=b;}
        else second=std::max(second,overlap);
    }
    ambiguous=second>0 && best<2*second;
    if(ambiguous)return {};
    return found;
}
bool road_centered(const cv::Mat& image,BoardDebugFrame& out) {
    const auto near=find_start_line(image,34,6),far=find_start_line(image,64,6); // 原图85/55行。
    if(!near.valid || !far.valid)return false;
    out.near_center=(near.left_x+near.right_x)/2;
    out.far_center=(far.left_x+far.right_x)/2;
    if(near.left_x<=1 || near.right_x>=158 || far.left_x<=1 || far.right_x>=158 ||
        near.right_x-near.left_x<far.right_x-far.left_x+6 ||
        std::abs(out.near_center-79.5)>20 || std::abs(out.far_center-79.5)>20 ||
        std::abs(out.near_center-out.far_center)>8)return false;
    for(int y=55;y<=85;++y) {
        const int x=cvRound(out.far_center+(out.near_center-out.far_center)*(y-55)/30.0);
        for(int dx=-2;dx<=2;++dx)if(image.at<uchar>(y,x+dx)!=255)return false;
    }
    return true; // 仅直路几何恢复，不证明车辆后部已越过障碍。
}
}
const char* board_debug_phase_name(BoardDebugPhase phase) {
    switch(phase) {
    case BoardDebugPhase::Search:return "SEARCH";
    case BoardDebugPhase::Approach:return "APPROACH";
    case BoardDebugPhase::TurnOut:return "TURN_OUT";
    case BoardDebugPhase::Alongside:return "ALONGSIDE";
    case BoardDebugPhase::Return:return "RETURN";
    case BoardDebugPhase::Complete:return "VISUAL_COMPLETE";
    case BoardDebugPhase::Uncertain:return "UNCERTAIN";
    }
    return "UNCERTAIN";
}
BoardDebugFrame BoardDebugProcessor::update(const cv::Mat& image,std::uint64_t number,
    std::uint64_t ms,BoardDirection direction,const BoardDebugTuning& t) {
    auto uncertain=[&](const char* reason) {out_.phase=BoardDebugPhase::Uncertain;out_.reason=reason;return out_;};
    out_.base={};out_.clipped={};out_.road_centered=false;out_.near_center=out_.far_center=-1;
    if(image.type()!=CV_8UC1 || image.size()!=cv::Size(160,120) ||
        (direction!=BoardDirection::Left && direction!=BoardDirection::Right) ||
        t.near_y<25 || t.near_y>=t.side_y || t.side_y>87 || t.side_pixels<5 || t.side_pixels>50 ||
        t.lost_ms<120 || t.lost_ms>1000 || t.recover_ms<200 || t.recover_ms>3000)return uncertain("BAD_INPUT");
    cv::Mat invalid;cv::inRange(image,1,254,invalid);
    if(cv::countNonZero(invalid))return uncertain("NOT_BINARY");
    if(timed_ && (ms<=time_ || ms-time_>250))return uncertain("FRAME_TIME_GAP");
    if(timed_ && direction!=direction_)return uncertain("DIRECTION_CHANGED_RESET_REQUIRED");
    timed_=true;time_=ms;direction_=direction;
    const auto start=find_start_line(image,27,6);
    out_.base=tracker_.update(image,start,number,ms,25);
    out_.road_centered=road_centered(image,out_);
    if(out_.phase==BoardDebugPhase::Uncertain || out_.phase==BoardDebugPhase::Complete)return out_;
    if(out_.phase!=BoardDebugPhase::Search && !start.valid)return uncertain("ROAD_LOST");
    const bool seen=out_.base.observed && out_.base.confirmed;
    if(out_.phase==BoardDebugPhase::Search) {
        out_.reason=out_.base.observed?"CONFIRMING_BASE":"SEARCH_BASE";
        if(seen) {id_=out_.base.id;out_.target_id=id_;last_seen_=ms;last_box_=out_.base.current.box;
            out_.phase=BoardDebugPhase::Approach;out_.reason="BASE_CONFIRMED";}
        return out_;
    }
    if(out_.base.observed && out_.base.id!=id_)return uncertain("TARGET_CHANGED");
    if(seen) {last_box_=out_.base.current.box;last_seen_=ms;}
    const bool near=seen && last_box_.br().y-1>=t.near_y;
    switch(out_.phase) {
    case BoardDebugPhase::Approach:
        out_.reason="WAIT_NEAR_BASE";
        if(near) {out_.phase=BoardDebugPhase::TurnOut;out_.reason="NEAR_BASE_START_TURN";}
        else if(ms-last_seen_>static_cast<unsigned>(t.lost_ms))return uncertain("BASE_LOST_BEFORE_TURN");
        break;
    case BoardDebugPhase::TurnOut:
        out_.reason="WAIT_OPPOSITE_SIDE_AND_NEAR";
        if(seen && opposite(last_box_,direction,t.side_pixels) && last_box_.br().y-1>=t.side_y) {
            out_.phase=BoardDebugPhase::Alongside;out_.reason="BASE_OPPOSITE_NEAR";
        } else if(ms-last_seen_>static_cast<unsigned>(t.lost_ms))return uncertain("BASE_LOST_BEFORE_SIDE");
        break;
    case BoardDebugPhase::Alongside:
        out_.reason="WAIT_MEASURED_NEAR_EDGE_EXIT";
        if(seen) {edge_hits_=0;break;}
        // 裁切续接最多1.2秒，且每步必须有本帧相交黑连通块，不能无限外推。
        if(ms-last_seen_>1200 && partial_ms_>0 && ms-partial_ms_<=250)
            return uncertain("CLIPPED_TRACK_TIMEOUT");
        if(ms-last_seen_<=1200 && (partial_ms_==0 || ms-partial_ms_<=250)) {
            bool ambiguous=false;
            out_.clipped=clipped_base(image,last_box_,direction,t.side_pixels,ambiguous);
            if(ambiguous)return uncertain("AMBIGUOUS_EDGE_CANDIDATES");
        }
        if(!out_.clipped.empty()) {
            last_box_=out_.clipped;partial_ms_=ms;
            if(++edge_hits_>=2)out_.edge_evidence=true;
            out_.reason="CLIPPED_CURRENT_EDGE_CANDIDATE";
        } else {
            edge_hits_=0;
            const auto last=std::max(last_seen_,partial_ms_);
            if(ms-last>static_cast<unsigned>(t.lost_ms)) {
                if(!out_.edge_evidence)return uncertain("LOST_WITHOUT_EDGE_EVIDENCE");
                if(last_box_.y<87 || last_box_.height>3)return uncertain("LOST_WITHOUT_EXIT_TAIL");
                out_.phase=BoardDebugPhase::Return;out_.reason="VISUAL_EDGE_EXIT_ONLY";
            }
        }
        break;
    case BoardDebugPhase::Return:
        if(out_.base.observed)return uncertain("BASE_REAPPEARED");
        out_.reason="WAIT_CENTERED_ROAD";
        if(!out_.road_centered)recovering_=false;
        else {
            if(!recovering_) {recover_since_=ms;recovering_=true;}
            if(ms-recover_since_>=static_cast<unsigned>(t.recover_ms)) {
                out_.phase=BoardDebugPhase::Complete;out_.reason="VISUAL_RECOVERY_ONLY";
            }
        }
        break;
    default:break;
    }
    return out_;
}
void draw_board_debug(cv::Mat& image,const BoardDebugFrame& f,const BoardDebugTuning& t) {
    draw_board_track(image,f.base,25);
    if(!f.clipped.empty())cv::rectangle(image,f.clipped,{0,165,255},1);
    cv::line(image,{0,t.near_y},{159,t.near_y},{130,80,0});
    cv::line(image,{0,t.side_y},{159,t.side_y},{130,80,0});
    if(f.road_centered)cv::line(image,{f.far_center,55},{f.near_center,85},{0,255,0},1);
    else {
        if(f.far_center>=0)cv::circle(image,{f.far_center,55},1,{200,100,0});
        if(f.near_center>=0)cv::circle(image,{f.near_center,85},1,{200,100,0});
    }
    cv::putText(image,board_debug_phase_name(f.phase),{2,17},cv::FONT_HERSHEY_SIMPLEX,0.3,{0,220,255},1);
}
}
