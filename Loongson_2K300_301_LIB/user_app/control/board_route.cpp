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
    if(!std::isfinite(r.arrival_forward_mm) || r.arrival_forward_mm<20 || r.arrival_forward_mm>1000 ||
        !std::isfinite(r.arrival_slope) || std::abs(r.arrival_slope)>1)return false;
    if(!std::isfinite(r.speed_mps) || r.speed_mps<.05 || r.speed_mps>7 ||
        !std::isfinite(r.accel_mps2) || r.accel_mps2<.05 || r.accel_mps2>5 ||
        !std::isfinite(r.decel_mps2) || r.decel_mps2<.05 || r.decel_mps2>5)return false;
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
    if(out_.stage==RouteStage::Idle) {route_=r;out_.token=r.token;out_.stage=RouteStage::Drive;out_.reason="follow_crop_reference";}
    if(r.token!=route_.token || r.final_heading_deg!=route_.final_heading_deg ||
        r.arrival_forward_mm!=route_.arrival_forward_mm || r.arrival_slope!=route_.arrival_slope ||
        r.speed_mps!=route_.speed_mps || r.accel_mps2!=route_.accel_mps2 || r.decel_mps2!=route_.decel_mps2)return fail("route_changed");
    for(int i=0;i<4;++i)if(r.points[i].x!=route_.points[i].x || r.points[i].y!=route_.points[i].y)return fail("route_changed");
    elapsed_+=dt;if(elapsed_>45)return fail("route_timeout");
    const double heading_mid=(out_.heading_deg+yaw*dt*.5)*pi/180;
    const double travel=(left+right)*.5*1000*dt;
    out_.x+=travel*std::sin(heading_mid);out_.y+=travel*std::cos(heading_mid);
    out_.heading_deg=wrap(out_.heading_deg+yaw*dt);
    const double sn=std::sin(out_.heading_deg*pi/180),cs=std::cos(out_.heading_deg*pi/180);
    const auto& goal=route_.points[out_.target];
    const double dx=goal.x-out_.x,dy=goal.y-out_.y;
    const double gx=dx*cs-dy*sn,gy=dx*sn+dy*cs;
    out_.distance_mm=std::max(0.0,gy-route_.arrival_slope*gx-route_.arrival_forward_mm);
    out_.allow_black=true;
    // 到点按P在当前车体中的投影是否触及裁切下沿，绝不再等车轴开到P。
    if(out_.stage!=RouteStage::FinalAlign && out_.distance_mm<=2) {
        if(out_.target<3)++out_.target;
        else {out_.stage=RouteStage::FinalAlign;out_.reason="final_align";out_.speed_mps=0;}
    }
    double yaw_target=0,speed_target=0;
    if(out_.stage==RouteStage::FinalAlign) {
        out_.heading_error_deg=wrap(route_.final_heading_deg-out_.heading_deg);
        yaw_target=clamp(out_.heading_error_deg*3,-75,75);
        if(std::abs(out_.heading_error_deg)<=3 && std::abs(yaw)<8)settled_+=dt;else settled_=0;
        if(settled_>=.08) {
            out_.stage=RouteStage::Done;out_.reason="done";out_.allow_black=false;
            out_.speed_mps=out_.yaw_dps=0;return out_;
        }
    } else {
        // 跟随的是裁切下沿中心参考点F，而非车轴。40mm前瞻跨过折点，减少逐点停车。
        const RoutePoint front{out_.x+route_.arrival_forward_mm*sn,out_.y+route_.arrival_forward_mm*cs};
        RoutePoint a=out_.target?route_.points[out_.target-1]:RoutePoint{0,route_.arrival_forward_mm};
        auto b=route_.points[out_.target];
        const double vx=b.x-a.x,vy=b.y-a.y,len2=vx*vx+vy*vy;
        const double t=len2>1?clamp(((front.x-a.x)*vx+(front.y-a.y)*vy)/len2,0,1):0;
        RoutePoint aim{a.x+t*vx,a.y+t*vy};double ahead=40;
        for(int i=out_.target;i<4;++i) {
            b=route_.points[i];const double length=std::hypot(b.x-aim.x,b.y-aim.y);
            if(length>ahead) {aim={aim.x+(b.x-aim.x)*ahead/length,aim.y+(b.y-aim.y)*ahead/length};break;}
            ahead-=length;aim=b;
        }
        const double ex=(aim.x-front.x)*cs-(aim.y-front.y)*sn;
        const double ey=(aim.x-front.x)*sn+(aim.y-front.y)*cs;
        out_.heading_error_deg=std::atan2(ex,ey)*180/pi;
        // 前向参考点的平面速度由v与L*omega组成；不套用汽车方向盘/轴距模型。
        const double speed=std::min(route_.speed_mps,max_speed),gain=speed/.04;
        speed_target=clamp(gain*ey*.001,0,speed);
        yaw_target=clamp(gain*ex/route_.arrival_forward_mm*180/pi,-75,75);
        out_.reason="follow_crop_reference";
    }
    // 仅此独立绕行模块：限制目标变化，路段切换不清零前进速度。
    out_.speed_mps+=clamp(speed_target-out_.speed_mps,-route_.decel_mps2*dt,route_.accel_mps2*dt);
    out_.yaw_dps+=clamp(yaw_target-out_.yaw_dps,-90*dt,90*dt);
    return out_;
}
}
