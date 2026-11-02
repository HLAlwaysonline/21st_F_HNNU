#include "board_route.hpp"
#include <algorithm>
#include <cmath>
namespace cruise {
namespace {
constexpr double pi=3.14159265358979323846;
double wrap(double a) {return std::remainder(a,360.0);}
double clamp(double x,double low,double high) {return std::max(low,std::min(high,x));}
}
bool valid_board_route(const BoardRouteCommand& r) {
    if(!r.valid || !r.token || !std::isfinite(r.final_heading_deg) || std::abs(r.final_heading_deg)>180)return false;
    RoutePoint previous;
    for(const auto& p:r.points) {
        if(!std::isfinite(p.x) || !std::isfinite(p.y) || std::abs(p.x)>3000 || p.y<0 || p.y>4000 ||
            std::hypot(p.x-previous.x,p.y-previous.y)<20 || std::hypot(p.x-previous.x,p.y-previous.y)>2000)return false;
        previous=p;
    }
    return true;
}
BoardRouteFeedback BoardRouteFollower::update(const BoardRouteCommand& r,double dt,double yaw,
    double left,double right,double max_speed) {
    auto fail=[&](const char* why) {
        out_.stage=RouteStage::Fault;out_.reason=why;out_.allow_black=false;out_.speed_mps=out_.yaw_dps=0;return out_;
    };
    if(out_.stage==RouteStage::Fault || out_.stage==RouteStage::Done)return out_;
    if(!valid_board_route(r) || !std::isfinite(dt) || dt<=0 || dt>.020 || !std::isfinite(yaw) || std::abs(yaw)>2000 ||
        !std::isfinite(left) || !std::isfinite(right) || std::abs(left)>7 || std::abs(right)>7 ||
        !std::isfinite(max_speed) || max_speed<=0 || max_speed>7)return fail("route_input");
    if(out_.stage==RouteStage::Idle) {route_=r;out_.stage=RouteStage::Align;out_.reason="align";}
    if(r.token!=route_.token || r.final_heading_deg!=route_.final_heading_deg)return fail("route_changed");
    for(int i=0;i<4;++i)if(r.points[i].x!=route_.points[i].x || r.points[i].y!=route_.points[i].y)return fail("route_changed");
    elapsed_+=dt;if(elapsed_>45)return fail("route_timeout");
    const double heading_mid=(out_.heading_deg+yaw*dt*.5)*pi/180;
    const double travel=(left+right)*.5*1000*dt;
    out_.x+=travel*std::sin(heading_mid);out_.y+=travel*std::cos(heading_mid);
    out_.heading_deg=wrap(out_.heading_deg+yaw*dt);
    const auto& goal=route_.points[out_.target];
    const double dx=goal.x-out_.x,dy=goal.y-out_.y;
    out_.distance_mm=std::hypot(dx,dy);out_.speed_mps=out_.yaw_dps=0;out_.allow_black=true;
    if(out_.stage!=RouteStage::FinalAlign && out_.distance_mm<=10) {
        settled_=0;
        if(out_.target<3) {++out_.target;out_.stage=RouteStage::Align;out_.reason="align";}
        else {out_.stage=RouteStage::FinalAlign;out_.reason="final_align";}
        return out_; // 到点先收前进目标，下一拍再给新方向。
    }
    const double desired=out_.stage==RouteStage::FinalAlign?route_.final_heading_deg:std::atan2(dx,dy)*180/pi;
    out_.heading_error_deg=wrap(desired-out_.heading_deg);
    out_.yaw_dps=clamp(out_.heading_error_deg*3,-90,90);
    if(out_.stage==RouteStage::Align || out_.stage==RouteStage::FinalAlign) {
        if(std::abs(out_.heading_error_deg)<=3 && std::abs(yaw)<8)settled_+=dt;else settled_=0;
        if(settled_>=.08) {
            settled_=0;
            if(out_.stage==RouteStage::FinalAlign) {
                out_.stage=RouteStage::Done;out_.reason="done";out_.allow_black=false;out_.yaw_dps=0;
            } else {out_.stage=RouteStage::Drive;out_.reason="drive";}
        }
    } else if(std::abs(out_.heading_error_deg)>35) {
        out_.stage=RouteStage::Align;out_.reason="align";settled_=0;
    } else out_.speed_mps=std::min(max_speed,out_.distance_mm*.0015)*std::max(0.0,std::cos(out_.heading_error_deg*pi/180));
    return out_;
}
}
