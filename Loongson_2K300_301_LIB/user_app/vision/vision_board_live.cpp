#include "vision_board_live.hpp"
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <algorithm>
#include <cmath>
namespace vision {
bool valid_board_live_tuning(const BoardLiveTuning& t) {
    const auto& s=t.stages;
    return s.near_y>=25 && s.near_y<s.side_y && s.side_y<=87 && s.side_pixels>=5 && s.side_pixels<=50 &&
        s.lost_ms>=120 && s.lost_ms<=1000 && s.recover_ms>=200 && s.recover_ms<=3000 &&
        t.vehicle_width_mm>=0 && t.vehicle_width_mm<=600 && t.margin_mm>=0 && t.margin_mm<=150 &&
        t.route_speed_mmps>=50 && t.route_speed_mmps<=7000 && t.route_accel_mmps2>=50 && t.route_accel_mmps2<=5000 &&
        t.route_decel_mmps2>=50 && t.route_decel_mmps2<=5000 &&
        (t.plan_mode>=0 && t.plan_mode<=2) && valid_board_plan_tuning(t.plan) &&
        (t.direction==BoardDirection::Left || t.direction==BoardDirection::Right);
}
std::string board_live_values(const BoardLiveTuning& t) {
    const auto& s=t.stages;std::ostringstream o;
    o<<"{\"near_y\":"<<s.near_y<<",\"side_pixels\":"<<s.side_pixels<<",\"side_y\":"<<s.side_y
     <<",\"lost_ms\":"<<s.lost_ms<<",\"recover_ms\":"<<s.recover_ms
     <<",\"vehicle_width_mm\":"<<t.vehicle_width_mm<<",\"margin_mm\":"<<t.margin_mm
     <<",\"right\":"<<(t.direction==BoardDirection::Right?1:0)<<",\"plan_mode\":"<<t.plan_mode
     <<",\"angle_deg\":"<<t.plan.angle_deg<<",\"out_cm\":"<<t.plan.out_cm
     <<",\"pass_cm\":"<<t.plan.pass_cm<<",\"return_cm\":"<<t.plan.return_cm
     <<",\"route_speed_mmps\":"<<t.route_speed_mmps<<",\"route_accel_mmps2\":"<<t.route_accel_mmps2
     <<",\"route_decel_mmps2\":"<<t.route_decel_mmps2<<'}';return o.str();
}
namespace {
// 用已有地面标定核对横向占用；不是整车长度、动态制动距离或标定准确性的证明。
bool width_clear(const cv::Mat& image,const std::vector<cv::Point2f>& path,
    const cv::Mat& H,const cv::Mat& inverse,float half_width) {
    if(path.size()<3 || H.empty() || inverse.empty())return false;
    std::vector<cv::Point2f> ground;cv::perspectiveTransform(path,ground,H);
    bool started=false;
    for(std::size_t i=0;i<ground.size();++i) {
        const auto delta=ground[std::min(i+1,ground.size()-1)]-ground[i?i-1:0];
        const float length=static_cast<float>(cv::norm(delta));
        if(!std::isfinite(length) || length<0.01f)return false;
        const cv::Point2f normal{-delta.y/length,delta.x/length};
        std::vector<cv::Point2f> band;
        for(int j=-4;j<=4;++j)band.push_back(ground[i]+normal*(half_width*j/4));
        cv::perspectiveTransform(band,band,inverse);
        bool below=false;
        for(const auto& p:band) {
            if(!std::isfinite(p.x) || !std::isfinite(p.y) || p.x<1 || p.x>image.cols-2 || p.y<25)return false;
            below=below || p.y>89;
        }
        // 近端车体遮挡只允许略过最前面的截面，最迟80行必须完整可见；其后不跳过坏段。
        if(below) {if(!started && path[i].y>=80)continue;return false;}
        if(!started && path[i].y<80)return false;
        started=true;
        for(std::size_t j=0;j<band.size();++j) {
            const auto a=band[j?j-1:0],b=band[j];
            cv::LineIterator pixels(image,cv::Point(cvRound(a.x),cvRound(a.y)),cv::Point(cvRound(b.x),cvRound(b.y)),8);
            for(int n=0;n<pixels.count;++n,++pixels)if(**pixels!=255)return false;
        }
    }
    return started;
}
}
BoardLiveFrame BoardLiveProcessor::update(const cv::Mat& image,const DebugConfig& config,const BoardLiveTuning& t,
    const cv::Mat& H,const cv::Mat& inverse,std::uint64_t number,std::uint64_t ms,int top,const cruise::MotorState& motor,bool capture) {
    BoardLiveFrame f;
    auto invalid=[&](const char* reason) {
        f.path.result={};f.path.result.frame=number;f.path.result.timestamp_ms=ms;
        f.path.reason=reason;return f;
    };
    if(image.type()!=CV_8UC1 || image.size()!=cv::Size(160,120) || !valid_board_live_tuning(t) ||
        !valid_debug_config(config,120) || top!=25)return invalid("BAD_INPUT");
    f.state=stages_.update(image,number,ms,t.direction,t.stages);
    if(t.plan_mode==2) {
        if(t.vehicle_width_mm<=0)return invalid("VEHICLE_WIDTH_REQUIRED");
        const auto& b=f.state.base;
        if(capture && motor.mode==cruise::MotorMode::Stopped && motor.control_age_ms<=20 && motor.yaw_valid &&
            motor.motion_age_ms>=200 && std::isfinite(motor.left_mps) && std::isfinite(motor.right_mps) &&
            std::abs(motor.measured_yaw_dps)<=1 &&
            b.observed && b.confirmed && b.current.box.br().y-1>=t.stages.near_y) {
            f.capture=capture_board_click(image,H,inverse,number,motor.motion_epoch,image.rows-config.bottom_skip-1);
            f.capture.left_position_mm=motor.left_position_mm;f.capture.right_position_mm=motor.right_position_mm;
            f.capture.gyro_motion_epoch=motor.gyro_motion_epoch;
        }
        const auto pose=motor.route.token==t.route.token?motor.route:cruise::BoardRouteFeedback{};
        f.arrival_row=image.rows-config.bottom_skip-1;f.route_target=pose.target;
        if(!t.route.valid)return invalid("CLICK_ROUTE_REQUIRED");
        if(!t.route_to_image.empty()) {
            std::vector<cv::Point2f> local;const double angle=pose.heading_deg*3.14159265358979323846/180;
            for(const auto& p:t.route.points) {
                const double dx=p.x-pose.x,dy=p.y-pose.y;
                local.emplace_back(dx*std::cos(angle)-dy*std::sin(angle),dx*std::sin(angle)+dy*std::cos(angle));
            }
            cv::perspectiveTransform(local,local,t.route_to_image);
            for(int i=0;i<4;++i) {
                f.route_image[i]=local[i];const auto& p=local[i];
                f.route_visible[i]=std::isfinite(p.x) && std::isfinite(p.y) && p.x>=0 && p.x<160 && p.y>=25 && p.y<=f.arrival_row+.5;
            }
        }

        f.path.result.frame=number;f.path.result.timestamp_ms=ms;
        f.path.result.valid=f.path.result.target_found=true;f.path.result.board_debug=true;
        f.path.result.target_y=55;f.path.result.center_x2=160;f.path.result.source=PathSource::BoardRoute;
        f.path.result.board_route=t.route;f.path.reason="CLICK_ROUTE_READY";
        return f; // 仅本模式的锁定路线不执行普通白地/丢路状态判定；仍要求新鲜相机帧。
    }
    const auto start=find_start_line(image,config.bottom_skip,config.min_width);
    trace_borders(image,start,f.left,f.right,top);
    if(!start.valid)return invalid("NO_ROAD");
    const auto left=process_border(f.left,image.size()),right=process_border(f.right,image.size());
    const auto observed=make_road_trace(f.left,f.right,left,right,start,image.cols,config,top);
    auto selected=config;selected.lookahead=start.y-55;
    f.path=select_guidance_path(image,start,observed,{},selected,number,ms,top);
    if(f.state.phase==BoardDebugPhase::Uncertain)return invalid("STATE_UNCERTAIN");
    if(t.plan_mode) {
        const auto& b=f.state.base;
        if(!b.observed || !b.confirmed)return invalid("PLAN_WAIT_TARGET");
        if(b.current.box.br().y-1<t.stages.near_y)return invalid("PLAN_WAIT_ROW");
        f.plan=make_board_four_point_plan(t.direction,t.plan);
        // 只取本帧双边中点的局部方向；不足时仍给局部四点示意，不伪造相机投影。
        cv::Point2f origin,forward;bool have_origin=false,have_forward=false;
        for(const auto& p:observed.center) {
            if(p.y>89)continue;
            if(!have_origin) {origin=p;have_origin=true;}
            if(p.y<=origin.y-12) {forward=p;have_forward=true;break;}
        }
        if(have_forward)project_board_four_point_plan(f.plan,origin,forward,H,inverse);
        else f.plan.reason="PLAN_NO_GROUND_REFERENCE";
        return invalid("FOUR_POINT_PREVIEW_ONLY"); // 越界黑地不当成障碍，也不当成已核验可行驶区。
    }
    // 完成视觉实验后停车，不把新一次障碍或待验证的通过过程自动接成长巡航。
    if(f.state.phase==BoardDebugPhase::Complete)return invalid("EPISODE_COMPLETE_STOP");
    if(f.state.phase==BoardDebugPhase::Return)return invalid("PASS_CLEARANCE_UNVERIFIED");
    const bool bypass=f.state.phase==BoardDebugPhase::Approach || f.state.phase==BoardDebugPhase::TurnOut ||
        f.state.phase==BoardDebugPhase::Alongside;
    if(bypass) {
        if(t.vehicle_width_mm<=0)return invalid("VEHICLE_WIDTH_REQUIRED");
        const bool use_left=t.direction==BoardDirection::Left;
        const auto side=make_normal_guidance(image,start,use_left?f.left:f.right,use_left,H,inverse,
            selected,number,ms,top,static_cast<float>(t.vehicle_width_mm+2*t.margin_mm));
        if(!side.result.valid)return invalid("NO_SIDE_ROUTE");
        f.path=side;
        const float shift=(start.left_x+start.right_x)*0.5f-side.center.front().x;
        // 从当前近端位置接入沿弯曲边界偏移的路线，不锁死起始绝对航向。
        for(auto& p:f.path.center) {
            const float blend=std::max(0.0f,std::min(1.0f,(89-p.y)/34));
            p.x+=shift*(1-blend);
        }
        f.path.path_source=use_left?PathSource::LeftNormal:PathSource::RightNormal;
        f.path.reason=use_left?"BYPASS_LEFT":"BYPASS_RIGHT";
    }
    // 只核验本拍从可见近端到控制目标的连续路段，不能因更远端超出ROI而误拒绝。
    auto& center=f.path.center;
    center.erase(std::remove_if(center.begin(),center.end(),[](cv::Point2f p) {return p.y>89 || p.y<55;}),center.end());
    if(t.vehicle_width_mm>0 && f.path.result.valid &&
        !width_clear(image,f.path.center,H,inverse,t.vehicle_width_mm*0.5f+t.margin_mm))return invalid("WIDTH_OR_OBSTACLE_BLOCKED");
    if(bypass) {
        // 逐段检查，避免点落白地但中间穿过目标板；不拿普通中线结果冒充绕障偏差。
        bool found=false;
        for(std::size_t i=0;i<f.path.center.size();++i) {
            const auto p=f.path.center[i];
            if(p.x<1 || p.x>158)return invalid("SIDE_OUTSIDE");
            const auto a=f.path.center[i?i-1:0];
            cv::LineIterator pixels(image,cv::Point(cvRound(a.x),cvRound(a.y)),cv::Point(cvRound(p.x),cvRound(p.y)),8);
            for(int n=0;n<pixels.count;++n,++pixels)if(**pixels!=255)return invalid("SIDE_BLOCKED");
            if(cvRound(p.y)==55) {f.path.result.center_x2=cvRound(2*p.x);found=true;}
        }
        if(!found)return invalid("SIDE_TARGET_MISSING");
        f.path.result.deviation_x2=f.path.result.center_x2-image.cols;
        f.path.result.source=f.path.path_source;
    }
    return f;
}
std::string board_live_json(const BoardLiveFrame& f) {
    const auto& b=f.state.base;const auto& r=f.path.result;std::ostringstream o;
    o<<"{\"source\":\"board\",\"frame\":"<<r.frame<<",\"timestamp_ms\":"<<r.timestamp_ms
     <<",\"stage\":"<<static_cast<int>(f.state.phase)<<",\"phase\":\""<<board_debug_phase_name(f.state.phase)
     <<"\",\"reason\":\""<<f.state.reason<<"\",\"route_reason\":\""<<f.path.reason
     <<"\",\"target_id\":"<<f.state.target_id<<",\"observed\":"<<(b.observed?"true":"false")
     <<",\"confirmed\":"<<(b.confirmed&&b.observed?"true":"false")<<",\"valid\":"<<(r.valid?"true":"false")
     <<",\"deviation\":"<<r.deviation_x2*0.5<<",\"target_y\":"<<r.target_y
     <<",\"center_points\":"<<f.path.center.size()<<",\"plan\":{\"generated\":"<<(f.plan.generated?"true":"false")
     <<",\"projected\":"<<(f.plan.projected?"true":"false")<<",\"current_frame_only\":true,\"reason\":\""<<f.plan.reason
     <<"\",\"origin\":\"visible_near_road\",\"points_mm\":[";
    if(f.plan.generated)for(int i=0;i<4;++i) {if(i)o<<',';o<<'['<<f.plan.local[i].x<<','<<f.plan.local[i].y<<']';}
    o<<"],\"image_points\":[";
    if(f.plan.generated)for(int i=0;i<4;++i) {
        if(i)o<<',';
        if(f.plan.projected && f.plan.visible[i])o<<'['<<f.plan.image[i].x<<','<<f.plan.image[i].y<<']';else o<<"null";
    }
    o<<"]},\"click_route\":{\"valid\":"<<(r.board_route.valid?"true":"false")<<",\"final_heading_deg\":"<<r.board_route.final_heading_deg<<",\"arrival_forward_mm\":"<<r.board_route.arrival_forward_mm<<",\"arrival_slope\":"<<r.board_route.arrival_slope<<",\"arrival_row\":"<<f.arrival_row<<",\"points_mm\":[";
    if(r.board_route.valid)for(int i=0;i<4;++i) {if(i)o<<',';const auto& p=r.board_route.points[i];o<<'['<<p.x<<','<<p.y<<']';}
    o<<"]}}";return o.str();
}
void draw_board_live(cv::Mat& image,const BoardLiveFrame& f,const BoardLiveTuning& t) {
    if(t.plan_mode==2) {
        draw_board_track(image,f.state.base,25);
        cv::putText(image,"IPM CROP FOLLOW",{2,10},cv::FONT_HERSHEY_SIMPLEX,.3,{0,220,255});
        cv::line(image,{0,f.arrival_row},{159,f.arrival_row},{255,220,0},1);
        for(int i=0;i<4;++i)if(f.route_visible[i]) {
            const cv::Point p(cvRound(f.route_image[i].x),cvRound(f.route_image[i].y));
            cv::circle(image,p,i==f.route_target?3:1,{255,0,255},1);
            cv::putText(image,"P"+std::to_string(i)+" EST",p+cv::Point(2,-2),cv::FONT_HERSHEY_SIMPLEX,.2,{255,0,255});
        }
    } else draw_board_debug(image,f.state,t.stages);
    for(std::size_t i=1;i<f.path.center.size();++i)cv::line(image,f.path.center[i-1],f.path.center[i],{0,0,255});
    draw_board_four_point_plan(image,f.plan);
    cv::putText(image,f.path.reason,{2,110},cv::FONT_HERSHEY_SIMPLEX,.25,{0,220,255});
}
}
