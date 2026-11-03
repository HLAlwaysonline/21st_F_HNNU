#include "vision_main_bypass.hpp"
#include "vision_board_click.hpp"
#include <opencv2/core.hpp>
#include <cmath>
namespace vision {
bool valid_main_bypass_config(const MainBypassConfig& c) {
    if(c.near_y<26 || c.near_y>90)return false;
    if(!c.enabled)return true;
    auto r=c.pattern;r.valid=true;r.token=1;r.arrival_forward_mm=board::kBoardP0AxleForwardMm;
    for(auto& p:r.points)p.y+=board::kBoardP0AxleForwardMm;
    if(c.pattern.points[0].x!=0 || c.pattern.points[0].y!=0 || !cruise::valid_board_route(r))return false;
    for(int i=1;i<4;++i)if(c.pattern.points[i].y<=c.pattern.points[i-1].y+10)return false;
    return c.pattern.points[1].x<=-20 && c.pattern.points[2].x<=-20;
}
namespace {
const char* align_route(const cv::Mat& image,const cv::Mat& H,const cv::Mat& inverse,
    const MainPathFrame& f,const MainBypassConfig& c,std::uint64_t token,cruise::BoardRouteCommand& route) {
    const int row=f.start.y;
    if(!f.start.valid || row<40 || row>118 || image.size()!=cv::Size(160,120))return "near_road_missing";
    // 用车前两行完整白带估计局部道路切线；不从目标板黑块推断道路方向。
    std::vector<cv::Point2f> ground{{79.5f,float(row)}};
    for(int y:{row,row-8}) {
        int x=cvRound((f.start.left_x+f.start.right_x)*.5);
        if(x<1 || x>158 || image.at<unsigned char>(y,x)!=255)return "near_road_missing";
        int l=x,r=x;while(l>0 && image.at<unsigned char>(y,l-1)==255)--l;
        while(r<159 && image.at<unsigned char>(y,r+1)==255)++r;
        if(l==0 || r==159 || r-l<6)return "near_road_missing";
        ground.emplace_back((l+r)*.5f,y);
    }
    if(H.size()!=cv::Size(3,3) || inverse.size()!=cv::Size(3,3) || H.type()!=CV_64FC1 ||
        inverse.type()!=CV_64FC1 || !cv::checkRange(H) || !cv::checkRange(inverse))return "ground_calibration_missing";
    cv::perspectiveTransform(ground,ground,H);
    for(auto p:ground)if(!std::isfinite(p.x) || !std::isfinite(p.y))return "ground_calibration_missing";
    const auto d=ground[2]-ground[1];
    if(d.y>=-1 || std::abs(d.x)>-d.y)return "road_tangent_uncertain";
    const double h=std::atan2(d.x,-d.y),sn=std::sin(h),cs=std::cos(h);
    auto snapshot=capture_board_click(image,H,inverse,token,0,row);
    if(!snapshot.id)return "ground_calibration_missing";
    std::array<cv::Point2f,4> pixels;
    for(int i=0;i<4;++i) {
        const auto p=c.pattern.points[i];const double x=p.x*(c.right?-1:1);
        pixels[i]={float((ground[0].x+x*cs+p.y*sn-snapshot.origin_x)/snapshot.mm_per_pixel),
                   float((ground[0].y+x*sn-p.y*cs-snapshot.origin_y)/snapshot.mm_per_pixel)};
    }
    // 复用点选标定：P0/P3必须落在当帧白路，P3局部切线可见；穿黑只放行中间绕行段。
    if(const auto error=calibrate_board_click(snapshot,pixels,c.right,token,route))return error;
    route.continuous=true;route.speed_mps=c.pattern.speed_mps;
    route.accel_mps2=c.pattern.accel_mps2;route.decel_mps2=c.pattern.decel_mps2;
    return nullptr;
}
}
MainBypassResult MainBypassProcessor::update(const cv::Mat& image,const DebugConfig&,
    const MainPathFrame& f,const cv::Mat& H,const cv::Mat& inverse,const MainBypassConfig& c,
    const cruise::MotorState& motor,std::uint64_t number,std::uint64_t ms) {
    MainBypassResult out;out.path=f.ring.guidance.result;
    const bool running=motor.mode==cruise::MotorMode::Cruise && !motor.board_cruise && !motor.ring_cruise;
    if((stage_==MainBypassStage::Following || stage_==MainBypassStage::Recover) &&
        motor.route.token==route_.token && motor.route.stage==cruise::RouteStage::Fault) {
        stage_=MainBypassStage::Fault;reason_=motor.route.reason;
    }
    if(revision_!=c.revision || (!running && stage_!=MainBypassStage::Fault)) {
        stage_=MainBypassStage::Watching;route_={};recover_since_=clear_since_=0;revision_=c.revision;
    }
    if(!c.enabled) {reason_="disabled";stage_=MainBypassStage::Watching;route_={};}
    else if(!valid_main_bypass_config(c)) {stage_=MainBypassStage::Fault;reason_="template_invalid";}
    else if(!running && stage_!=MainBypassStage::Fault)reason_="waiting_cruise";
    else if(stage_==MainBypassStage::Watching) {
        reason_="watching_target";
        const auto& track=f.board;
        if(!f.ring.active() && f.cross.phase==CrossPhase::Normal && track.observed && track.confirmed) {
            // 目标一旦稳定就准备弯速；不得等到开始横移后才从巡航速度骤降。
            out.path.board_route=c.pattern;out.path.board_route.valid=false;out.path.board_route.continuous=true;
            reason_="preparing_speed";
            if(track.current.box.y+track.current.box.height-1>=c.near_y) {
                if((motor.left_mps+motor.right_mps)*.5>std::min(c.pattern.speed_mps,motor.target_mps)+.1) {
                    stage_=MainBypassStage::Fault;reason_="entry_speed_too_high";
                } else if(const auto error=align_route(image,H,inverse,f,c,++token_,route_)) {stage_=MainBypassStage::Fault;reason_=error;}
                else {stage_=MainBypassStage::Following;reason_="following";}
            }
        }
    } else if(stage_==MainBypassStage::Following && motor.route.token==route_.token) {
        if(motor.route.stage==cruise::RouteStage::Fault) {stage_=MainBypassStage::Fault;reason_=motor.route.reason;}
        else if(motor.route.stage==cruise::RouteStage::Done) {stage_=MainBypassStage::Recover;recover_started_=ms;reason_="recovering_lane";}
    }
    const bool lane=out.path.valid && out.path.target_found && out.path.left_visible && out.path.right_visible &&
        out.path.road_width>0 && out.path.source!=PathSource::TrendPrediction &&
        !out.path.ring_debug && !out.path.board_debug;
    if(stage_==MainBypassStage::Recover) {
        if(!lane) {stage_=MainBypassStage::Fault;reason_="recovery_lane_missing";}
        else if(ms-recover_started_>4000) {stage_=MainBypassStage::Fault;reason_="recovery_timeout";}
        else if(std::abs(out.path.deviation_x2)<=20 && std::abs((motor.left_target_mps+motor.right_target_mps)*.5-motor.target_mps)<.02) {
            if(!recover_since_)recover_since_=ms;
            if(ms-recover_since_>=600) {stage_=MainBypassStage::Cooldown;reason_="cooldown";}
        } else recover_since_=0;
    }
    if(stage_==MainBypassStage::Cooldown) {
        if(f.board.observed)clear_since_=0;
        else if(!clear_since_)clear_since_=ms;
        else if(ms-clear_since_>=1000) {stage_=MainBypassStage::Watching;reason_="watching_target";route_={};}
    }
    if(stage_==MainBypassStage::Following || stage_==MainBypassStage::Recover) {
        route_.lane_valid=lane;route_.lane_deviation_px=control_deviation_px(out.path);
        out.path.valid=out.path.target_found=true;out.path.frame=number;out.path.timestamp_ms=ms;
        out.path.source=PathSource::BoardRoute;out.path.board_route=route_;
    } else if(stage_==MainBypassStage::Fault) {
        out.path.valid=false;out.path.target_found=false;out.path.board_route={};out.path.board_route.stop=true;
    }
    out.stage=stage_;out.reason=reason_;return out;
}
}
