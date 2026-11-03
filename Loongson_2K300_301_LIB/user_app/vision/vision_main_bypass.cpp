#include "vision_main_bypass.hpp"
#include "vision_board_click.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
namespace vision {
bool valid_main_bypass_config(const MainBypassConfig& c) {
    if(c.near_y<26 || c.near_y>90)return false;
    if(!c.enabled)return true;
    if(c.right)return false; // 主程序本轮只接入已验证的左绕；独立右绕调试不受影响。
    auto r=c.pattern;r.valid=true;r.token=1;r.arrival_forward_mm=board::kBoardP0AxleForwardMm;
    for(auto& p:r.points)p.y+=board::kBoardP0AxleForwardMm;
    if(c.pattern.points[0].x!=0 || c.pattern.points[0].y!=0 || !cruise::valid_board_route(r))return false;
    for(int i=1;i<4;++i)if(c.pattern.points[i].y<=c.pattern.points[i-1].y+10)return false;
    return c.pattern.points[1].x<=-20 && c.pattern.points[2].x<=-20;
}
namespace {
const char* align_route(const cv::Mat& image,const cv::Mat& H,const cv::Mat& inverse,
    const MainPathFrame& f,const MainBypassConfig& c,std::uint64_t token,cruise::BoardRouteCommand& route,cv::Mat& projection) {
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
    const cv::Mat local_to_ground=(cv::Mat_<double>(3,3)<<1,0,ground[0].x,0,-1,ground[0].y+route.points[0].y,0,0,1);
    projection=inverse*local_to_ground;
    return nullptr;
}
GuidancePath near_approach(const cv::Mat& image,const MainPathFrame& f,const DebugConfig& c) {
    GuidancePath p;
    if(!f.start.valid || image.type()!=CV_8UC1 || f.start.y<40)return p;
    std::array<cv::Point2f,2> center;
    for(int i=0;i<2;++i) {
        const int y=f.start.y-8*i;int x=(f.start.left_x+f.start.right_x)/2;
        if(x<1 || x>=image.cols-1 || image.at<unsigned char>(y,x)!=255)return p;
        int l=x,r=x;
        while(l>0 && image.at<unsigned char>(y,l-1)==255)--l;
        while(r<image.cols-1 && image.at<unsigned char>(y,r+1)==255)++r;
        if(l==0 || r==image.cols-1 || r-l<6)return p;
        center[i]={(l+r)*.5f,float(y)};
    }
    const double slope=(center[1].x-center[0].x)/8;
    if(std::abs(slope)>1)return p;
    const int target=f.start.y-c.lookahead;
    if(target<25 || target>=f.start.y)return p;
    for(int y=f.start.y;y>=25;--y) {
        const float x=center[0].x+slope*(f.start.y-y);
        if(x<1 || x>=image.cols-1)break;
        p.center.emplace_back(x,y);
    }
    const double x=center[0].x+slope*(f.start.y-target);
    if(x<1 || x>=image.cols-1)return {};
    p.path_source=p.result.source=PathSource::BoardRoute;
    p.result.valid=p.result.target_found=true;p.result.target_y=target;
    p.result.center_x2=std::lround(x*2);p.result.deviation_x2=p.result.center_x2-(image.cols-1);
    p.result.valid_rows=p.center.size();p.reason="approach_near_road";return p;
}
}
MainBypassResult MainBypassProcessor::update(const cv::Mat& image,const DebugConfig& config,
    const MainPathFrame& f,const cv::Mat& H,const cv::Mat& inverse,const MainBypassConfig& c,
    const cruise::MotorState& motor,std::uint64_t number,std::uint64_t ms) {
    MainBypassResult out;out.path=f.ring.guidance.result;
    const bool running=motor.mode==cruise::MotorMode::Cruise && !motor.board_cruise && !motor.ring_cruise;
    const bool quiet=motor.mode==cruise::MotorMode::Stopped && motor.control_age_ms<=20 && motor.yaw_valid &&
        std::abs(motor.left_mps)<=.05 && std::abs(motor.right_mps)<=.05 && std::abs(motor.measured_yaw_dps)<=2;
    const bool actual=out.path.valid && out.path.target_found && out.path.source!=PathSource::TrendPrediction &&
        !f.ring.active() && !out.path.board_debug && !out.path.ring_debug;
    if(stage_==MainBypassStage::Watching && actual)last_lane_=f.ring.guidance;
    if((stage_==MainBypassStage::Following || stage_==MainBypassStage::Recover) &&
        motor.route.token==route_.token && motor.route.stage==cruise::RouteStage::Fault) {
        stage_=MainBypassStage::Fault;reason_=motor.route.reason;
    }
    if(revision_!=c.revision || (!running && stage_!=MainBypassStage::Fault && stage_!=MainBypassStage::Ready)) {
        stage_=MainBypassStage::Watching;route_={};route_to_image_.release();recover_since_=clear_since_=0;revision_=c.revision;
        approach_ms_=0;
    }
    if(!c.enabled) {reason_="disabled";stage_=MainBypassStage::Watching;route_={};}
    else if(!valid_main_bypass_config(c)) {stage_=MainBypassStage::Fault;reason_="template_invalid";}
    else if(!running && !quiet && stage_==MainBypassStage::Watching)reason_="waiting_control";
    if(c.enabled && stage_==MainBypassStage::Ready) {
        if(running) {stage_=MainBypassStage::Following;reason_="following";}
        else if(!quiet || motor.motion_epoch!=ready_epoch_ || !f.board.observed || !f.board.confirmed ||
                f.board.id!=ready_track_ || f.board.current.box.br().y-1<c.near_y) {
            stage_=MainBypassStage::Watching;route_={};route_to_image_.release();reason_="ready_invalidated";
        }
    }
    if(c.enabled && valid_main_bypass_config(c) && stage_==MainBypassStage::Watching && (running || quiet)) {
        reason_="watching_target";
        const auto& track=f.board;
        if(!f.ring.active() && f.cross.phase==CrossPhase::Normal && track.observed && track.confirmed) {
            // 目标一旦稳定就准备弯速；不得等到开始横移后才从巡航速度骤降。
            if(track.current.box.y+track.current.box.height-1>=c.near_y) {
                approach_ms_=0;
                if(running && (motor.left_mps+motor.right_mps)*.5>std::min(c.pattern.speed_mps,motor.target_mps)+.1) {
                    stage_=MainBypassStage::Fault;reason_="entry_speed_too_high";
                } else if(const auto error=align_route(image,H,inverse,f,c,++token_,route_,route_to_image_)) {stage_=MainBypassStage::Fault;reason_=error;}
                else {
                    stage_=running?MainBypassStage::Following:MainBypassStage::Ready;reason_=running?"following":"route_ready";
                    ready_epoch_=motor.motion_epoch;ready_track_=track.id;
                }
            } else {
                // 仅已确认目标板的接近阶段：沿此前有效路线穿过目标；无历史时用本帧完整近端白路起步。
                const auto near=near_approach(image,f,config);
                const bool usable_previous=last_lane_.result.valid && (!last_lane_.center.empty() && !near.center.empty() &&
                    std::abs(last_lane_.center.front().x-near.center.front().x)<=15);
                const auto& reference=actual?f.ring.guidance:usable_previous?last_lane_:near;
                if(!near.result.valid || !reference.result.valid) {stage_=MainBypassStage::Fault;reason_="approach_road_missing";}
                else {
                    out.path=reference.result;out.approach_line=reference.center;
                    out.path.frame=number;out.path.timestamp_ms=ms;out.path.source=PathSource::BoardRoute;
                    out.path.board_route=c.pattern;out.path.board_route.valid=false;out.path.board_route.continuous=true;
                    reason_=actual?"preparing_speed":"approach_previous_path";
                    if(running && !actual) {if(!approach_ms_)approach_ms_=ms;
                        if(ms-approach_ms_>5000) {stage_=MainBypassStage::Fault;reason_="approach_timeout";}}
                    else approach_ms_=0;
                }
            }
        } else if(approach_ms_ && running && !actual) {stage_=MainBypassStage::Fault;reason_="approach_target_lost";}
        else approach_ms_=0;
    } else if(stage_==MainBypassStage::Following && motor.route.token==route_.token) {
        if(motor.route.stage==cruise::RouteStage::Fault) {stage_=MainBypassStage::Fault;reason_=motor.route.reason;}
        else if(motor.route.stage==cruise::RouteStage::Done) {stage_=MainBypassStage::Recover;recover_started_=ms;reason_="recovering_lane";}
    }
    // 与普通循迹共用当帧白区核验结果；单边法线在弯道上同样可用于交接。
    const bool lane=actual && (out.path.source==PathSource::ObservedPair ||
        out.path.source==PathSource::LeftNormal || out.path.source==PathSource::RightNormal ||
        out.path.source==PathSource::EdgeMeeting);
    if(stage_==MainBypassStage::Recover) {
        reason_=lane?"recovering_lane":"recovering_reference";
        if(ms-recover_started_>4000) {stage_=MainBypassStage::Fault;reason_="recovery_timeout";}
        else if(lane && std::abs((motor.left_target_mps+motor.right_target_mps)*.5-motor.target_mps)<.02) {
            if(!recover_since_)recover_since_=ms;
            if(ms-recover_since_>=600) {stage_=MainBypassStage::Cooldown;reason_="cooldown";}
        } else recover_since_=0;
    }
    if(stage_==MainBypassStage::Cooldown) {
        if(f.board.observed)clear_since_=0;
        else if(!clear_since_)clear_since_=ms;
        else if(ms-clear_since_>=1000) {stage_=MainBypassStage::Watching;reason_="watching_target";route_={};}
    }
    if(stage_==MainBypassStage::Following || stage_==MainBypassStage::Recover || stage_==MainBypassStage::Ready) {
        route_.lane_valid=lane;route_.lane_deviation_px=control_deviation_px(out.path);
        out.path.valid=out.path.target_found=true;out.path.frame=number;out.path.timestamp_ms=ms;
        out.path.target_y=55;
        out.path.source=PathSource::BoardRoute;out.path.board_route=route_;
        const auto pose=motor.route.token==route_.token && stage_!=MainBypassStage::Ready?motor.route:cruise::BoardRouteFeedback{};
        out.target=pose.target;
        if(!route_to_image_.empty()) {
            const double angle=pose.heading_deg*3.14159265358979323846/180,sn=std::sin(angle),cs=std::cos(angle);
            const auto* h=route_to_image_.ptr<double>(2);
            const double front_depth=h[1]*route_.arrival_forward_mm+h[2];
            std::vector<cv::Point2f> local;
            for(int i=0;i<4;++i) {
                const auto p=route_.points[i];const double dx=p.x-pose.x,dy=p.y-pose.y;
                local.emplace_back(dx*cs-dy*sn,dx*sn+dy*cs);
                out.projected[i]=(h[0]*local.back().x+h[1]*local.back().y+h[2])*front_depth>0;
            }
            cv::perspectiveTransform(local,local,route_to_image_);
            for(int i=0;i<4;++i) {out.points[i]=local[i];out.projected[i]=out.projected[i] && std::isfinite(local[i].x) &&
                std::isfinite(local[i].y) && std::abs(local[i].x)<100000 && std::abs(local[i].y)<100000;}
        }
    } else if(stage_==MainBypassStage::Fault) {
        out.path.valid=false;out.path.target_found=false;out.path.board_route={};out.path.board_route.stop=true;
    }
    if(stage_==MainBypassStage::Fault && motor.route.token==route_.token)out.target=motor.route.target;
    out.stage=stage_;out.reason=reason_;return out;
}
void draw_main_bypass(cv::Mat& image,const MainBypassResult& f,int top,int bottom) {
    if(image.type()!=CV_8UC3 || top<0 || bottom>=image.rows || bottom<=top)return;
    auto overlay=image(cv::Rect(0,top,image.cols,bottom-top+1));
    const std::array<cv::Scalar,3> colors{{{255,255,0},{255,0,255},{0,165,255}}}; // 青：绕出，紫：侧行，橙：回归。
    for(std::size_t i=1;i<f.approach_line.size();++i)cv::line(overlay,f.approach_line[i-1]-cv::Point2f(0,top),
        f.approach_line[i]-cv::Point2f(0,top),{0,0,255},1);
    for(int i=0;i<3;++i)if(f.projected[i] && f.projected[i+1]) {
        cv::Point a(cvRound(f.points[i].x),cvRound(f.points[i].y)-top),b(cvRound(f.points[i+1].x),cvRound(f.points[i+1].y)-top);
        if(cv::clipLine(overlay.size(),a,b))cv::line(overlay,a,b,colors[i],1);
    }
    for(int i=0;i<4;++i)if(f.projected[i] && f.points[i].x>=0 && f.points[i].x<image.cols && f.points[i].y>=top && f.points[i].y<=bottom+.5) {
        const cv::Point p(cvRound(f.points[i].x),cvRound(f.points[i].y)-top);
        cv::circle(overlay,p,i==f.target?3:1,i==f.target?cv::Scalar(0,255,255):cv::Scalar(0,0,255),1);
        cv::putText(overlay,"P"+std::to_string(i),p+cv::Point(2,-2),cv::FONT_HERSHEY_SIMPLEX,.22,{0,0,255},1);
    }
}
}
