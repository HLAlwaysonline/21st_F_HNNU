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
    double left,double right,double max_speed,double max_yaw) {
    auto fail=[&](const char* why) {
        out_.stage=RouteStage::Fault;out_.reason=why;out_.allow_black=false;out_.speed_limit_mps=out_.speed_mps=out_.yaw_dps=0;return out_;
    };
    if(out_.stage==RouteStage::Fault || (out_.stage==RouteStage::Done && !route_.continuous))return out_;
    if(!valid_board_route(r) || !std::isfinite(dt) || dt<=0 || dt>.020 || !std::isfinite(yaw) || std::abs(yaw)>2000 ||
        !std::isfinite(left) || !std::isfinite(right) || std::abs(left)>7 || std::abs(right)>7 ||
        !std::isfinite(max_speed) || max_speed<=0 || max_speed>7 ||
        !std::isfinite(max_yaw) || max_yaw<=0 || max_yaw>1000)return fail("route_input");
    out_.yaw_limit_dps=max_yaw;
    if(out_.stage==RouteStage::Idle) {
        route_=r;out_.token=r.token;out_.stage=RouteStage::Drive;out_.reason="follow_crop_reference";
        if(r.continuous) {out_.speed_mps=std::max(0.,(left+right)*.5);out_.yaw_dps=yaw;}
    }
    if(r.token!=route_.token || r.final_heading_deg!=route_.final_heading_deg ||
        r.arrival_forward_mm!=route_.arrival_forward_mm || r.arrival_slope!=route_.arrival_slope ||
        r.speed_mps!=route_.speed_mps || r.accel_mps2!=route_.accel_mps2 || r.decel_mps2!=route_.decel_mps2 ||
        r.continuous!=route_.continuous)return fail("route_changed");
    for(int i=0;i<4;++i)if(r.points[i].x!=route_.points[i].x || r.points[i].y!=route_.points[i].y)return fail("route_changed");
    elapsed_+=dt;if(elapsed_>45)return fail("route_timeout");
    const double heading_mid=(out_.heading_deg+yaw*dt*.5)*pi/180;
    const double travel=(left+right)*.5*1000*dt;
    out_.x+=travel*std::sin(heading_mid);out_.y+=travel*std::cos(heading_mid);
    out_.heading_deg=wrap(out_.heading_deg+yaw*dt);
    if(out_.stage==RouteStage::Done) {
        // 下沿触及P3时车轴尚在后方；短暂沿已标定终点切线纠偏，等当帧道路接管。
        if(r.lane_valid)return out_;
        settled_+=dt;recovery_travel_+=std::abs(travel);
        if(settled_>.8 || recovery_travel_>400)return fail("recovery_lane_missing");
        follow_continuous(dt,yaw,max_speed,max_yaw);
        out_.allow_black=false;
        return out_;
    }
    const double sn=std::sin(out_.heading_deg*pi/180),cs=std::cos(out_.heading_deg*pi/180);
    const auto& goal=route_.points[out_.target];
    const double dx=goal.x-out_.x,dy=goal.y-out_.y;
    const double gx=dx*cs-dy*sn,gy=dx*sn+dy*cs;
    out_.distance_mm=std::max(0.0,gy-route_.arrival_slope*gx-route_.arrival_forward_mm);
    out_.allow_black=true;
    // 到点按P在当前车体中的投影是否触及裁切下沿，绝不再等车轴开到P。
    if(out_.stage!=RouteStage::FinalAlign && out_.distance_mm<=2) {
        if(out_.target<3)++out_.target;
        else if(r.continuous) {out_.stage=RouteStage::Done;out_.reason="lane_handover";out_.allow_black=false;return out_;}
        else {out_.stage=RouteStage::FinalAlign;out_.reason="final_align";out_.speed_mps=0;}
    }
    if(r.continuous)return follow_continuous(dt,yaw,max_speed,max_yaw);
    double yaw_target=0,speed_target=0;
    out_.speed_limit_mps=0;
    if(out_.stage==RouteStage::FinalAlign) {
        out_.heading_error_deg=wrap(route_.final_heading_deg-out_.heading_deg);
        yaw_target=clamp(out_.heading_error_deg*3,-max_yaw,max_yaw);
        if(std::abs(out_.heading_error_deg)<=3 && std::abs(yaw)<8)settled_+=dt;else settled_=0;
        if(settled_>=.08) {
            out_.stage=RouteStage::Done;out_.reason="done";out_.allow_black=false;
            out_.speed_mps=out_.yaw_dps=0;return out_;
        }
    } else {
        // 跟随裁切下沿参考点F；先规划弯速，再取0.25秒前瞻，避免高速仍只看4厘米。
        const RoutePoint front{out_.x+route_.arrival_forward_mm*sn,out_.y+route_.arrival_forward_mm*cs};
        RoutePoint a=out_.target?route_.points[out_.target-1]:RoutePoint{0,route_.arrival_forward_mm};
        auto b=route_.points[out_.target];
        const double vx=b.x-a.x,vy=b.y-a.y,len2=vx*vx+vy*vy;
        const double t=len2>1?clamp(((front.x-a.x)*vx+(front.y-a.y)*vy)/len2,0,1):0;
        RoutePoint aim{a.x+t*vx,a.y+t*vy};
        out_.cross_track_mm=std::hypot(front.x-aim.x,front.y-aim.y);
        if(out_.cross_track_mm>120)off_path_+=dt;else off_path_=0;
        if(off_path_>=.15)return fail("route_off_path");
        const double actual_speed=std::max(out_.speed_mps,std::abs((left+right)*.5));
        out_.reason="follow_crop_reference";
        double speed=std::min(route_.speed_mps,max_speed);
        const auto limit_speed=[&](double limit,const char* why) {
            if(limit<speed) {speed=std::max(0.,limit);out_.reason=why;}
        };
        // ponytail: 四点折线用固定80mm圆角估算弯速；不是障碍物轮廓/车身扫掠碰撞规划。
        // 0.4m/s²为本模块初始横向加速度策略，须实车标定；角速度上限由普通巡航传入。
        double remaining=std::hypot(route_.points[out_.target].x-front.x,route_.points[out_.target].y-front.y);
        const double braking_margin=actual_speed*.15;
        for(int i=out_.target;i<4;++i) {
            double corner_speed=0;
            if(i<3) {
                const auto prev=i?route_.points[i-1]:RoutePoint{0,route_.arrival_forward_mm};
                const auto p=route_.points[i],next=route_.points[i+1];
                const double turn=std::abs(std::atan2((p.x-prev.x)*(next.y-p.y)-(p.y-prev.y)*(next.x-p.x),
                    (p.x-prev.x)*(next.x-p.x)+(p.y-prev.y)*(next.y-p.y)));
                corner_speed=std::sqrt(.4*.08/std::max(.001,std::tan(turn*.5)));
            }
            limit_speed(std::sqrt(corner_speed*corner_speed+2*route_.decel_mps2*
                std::max(0.,remaining*.001-braking_margin)),i<3?"corner_brake":"end_brake");
            if(i<3)remaining+=std::hypot(route_.points[i+1].x-route_.points[i].x,route_.points[i+1].y-route_.points[i].y);
        }
        limit_speed(speed*clamp((120-out_.cross_track_mm)/80,0,1),"path_error");
        // 37.5°/s是弯速规划的舒适参考，不截断角速度指令；实际限幅统一用当前巡航值。
        const double side_fraction=std::abs(vx*cs-vy*sn)/std::max(1.,std::sqrt(len2));
        limit_speed(route_.arrival_forward_mm*.001*(std::min(37.5,max_yaw*.5)*pi/180)/std::max(.001,side_fraction),"turn_limit");
        out_.lookahead_mm=clamp(std::max(actual_speed,speed)*250,40,250);
        double ahead=out_.lookahead_mm;
        for(int i=out_.target;i<4;++i) {
            b=route_.points[i];const double length=std::hypot(b.x-aim.x,b.y-aim.y);
            if(length>ahead) {aim={aim.x+(b.x-aim.x)*ahead/length,aim.y+(b.y-aim.y)*ahead/length};break;}
            ahead-=length;aim=b;
        }
        const double ex=(aim.x-front.x)*cs-(aim.y-front.y)*sn;
        const double ey=(aim.x-front.x)*sn+(aim.y-front.y)*cs;
        out_.heading_error_deg=std::atan2(ex,ey)*180/pi;
        // 前向参考点的平面速度由v与L*omega组成；保留低速4/s带宽，设上限不再放大增益。
        double gain=std::min(4.,speed/(out_.lookahead_mm*.001));
        // 同比例缩放前向/横向速度，不能仅截断omega而保持高速前冲。
        const double required_yaw=gain*ex/route_.arrival_forward_mm*180/pi;
        if(std::abs(required_yaw)>max_yaw) {
            const double ratio=max_yaw/std::abs(required_yaw);gain*=ratio;speed*=ratio;out_.reason="turn_limit";
        }
        yaw_target=gain*ex/route_.arrival_forward_mm*180/pi;
        speed_target=clamp(gain*ey*.001,0,speed);
        // 转向指令的斜坡和陀螺仪实测都必须跟上；8°/s容差覆盖静止噪声及小误差。
        const double next_yaw=out_.yaw_dps+clamp(yaw_target-out_.yaw_dps,-90*dt,90*dt);
        if(std::abs(next_yaw-yaw)>25)turn_lag_+=dt;else turn_lag_=0;
        if(turn_lag_>=.8)return fail("route_turn_not_following");
        const double sign=yaw_target<0?-1.:1.;
        const double mismatch=std::max(std::abs(next_yaw-yaw),std::abs(next_yaw-yaw_target));
        const double follow=std::min(clamp((std::min(sign*next_yaw,sign*yaw)+8)/std::max(8.,std::abs(yaw_target)),0,1),
                                    clamp((33-mismatch)/25,0,1));
        if(follow<1) {speed_target*=follow;out_.reason="yaw_tracking";}
        out_.speed_limit_mps=speed_target;
    }
    // 仅此独立绕行模块：限制目标变化，路段切换不清零前进速度。
    out_.speed_mps+=clamp(speed_target-out_.speed_mps,-route_.decel_mps2*dt,route_.accel_mps2*dt);
    out_.yaw_dps=clamp(out_.yaw_dps+clamp(yaw_target-out_.yaw_dps,-90*dt,90*dt),-max_yaw,max_yaw);
    return out_;
}
BoardRouteFeedback BoardRouteFollower::follow_continuous(double dt,double yaw,double max_speed,double max_yaw) {
    // 三段Hermite曲线穿过四点；切线连续，点位到达仍由上面的裁切下沿投影决定。
    const auto& p=route_.points;
    const double end=route_.final_heading_deg*pi/180;
    const std::array<RoutePoint,4> tangent{{
        {0,.8*(p[1].y-p[0].y)},
        {(p[2].x-p[0].x)*.5,.8*std::min(p[1].y-p[0].y,p[2].y-p[1].y)},
        {(p[3].x-p[1].x)*.5,.8*std::min(p[2].y-p[1].y,p[3].y-p[2].y)},
        {std::sin(end)*.8*(p[3].y-p[2].y),std::cos(end)*.8*(p[3].y-p[2].y)}}};
    const double h=out_.heading_deg*pi/180,sn=std::sin(h),cs=std::cos(h),L=route_.arrival_forward_mm;
    const RoutePoint front{out_.x+L*sn,out_.y+L*cs};
    std::array<RoutePoint,121> curve;
    int count=0;
    if(out_.stage==RouteStage::Done) {
        for(int i=0;i<121;++i)curve[count++]={p[3].x+i*20*std::sin(end),p[3].y+i*20*std::cos(end)};
    } else {
        for(int segment=0;segment<3;++segment)for(int j=0;j<40;++j) {
            const double t=j/40.,t2=t*t,t3=t2*t;
            auto value=[&](double a,double b,double m,double n) {return (2*t3-3*t2+1)*a+(-2*t3+3*t2)*b+(t3-2*t2+t)*m+(t3-t2)*n;};
            curve[count++]={value(p[segment].x,p[segment+1].x,tangent[segment].x,tangent[segment+1].x),
                            value(p[segment].y,p[segment+1].y,tangent[segment].y,tangent[segment+1].y)};
        }
        curve[count++]=p[3];
    }
    int nearest=0;double error=1e30;
    for(int i=out_.stage==RouteStage::Done?0:std::max(0,(out_.target-1)*40-8);i<count;++i) {
        const double d=std::hypot(curve[i].x-front.x,curve[i].y-front.y);
        if(d<error) {error=d;nearest=i;}
    }
    out_.cross_track_mm=error;
    off_path_=error>120?off_path_+dt:0;
    if(off_path_>=.15) {out_.stage=RouteStage::Fault;out_.reason="route_off_path";out_.speed_mps=out_.yaw_dps=0;out_.allow_black=false;return out_;}
    out_.lookahead_mm=clamp(std::max(out_.speed_mps,route_.speed_mps)*80,40,150);
    auto aim=curve[nearest];double ahead=out_.lookahead_mm;
    for(int i=nearest+1;i<count;++i) {
        const double d=std::hypot(curve[i].x-aim.x,curve[i].y-aim.y);
        if(d>ahead) {aim={aim.x+(curve[i].x-aim.x)*ahead/d,aim.y+(curve[i].y-aim.y)*ahead/d};ahead=0;break;}
        ahead-=d;aim=curve[i];
    }
    if(ahead>0) {aim.x+=ahead*std::sin(end);aim.y+=ahead*std::cos(end);}
    const double ex=(aim.x-front.x)*cs-(aim.y-front.y)*sn;
    const double ey=(aim.x-front.x)*sn+(aim.y-front.y)*cs;
    out_.heading_error_deg=std::atan2(ex,ey)*180/pi;
    double speed=std::min(route_.speed_mps,max_speed);
    double required=speed*1000/std::max(20.,ey)*ex/L*180/pi;
    out_.reason=out_.stage==RouteStage::Done?"recovering_reference":"smooth_follow";
    if(std::abs(required)>max_yaw) {speed*=max_yaw/std::abs(required);required=std::copysign(max_yaw,required);out_.reason="turn_limit";}
    // ponytail: 由当前巡航上限约束连续转向；不是已测得的底盘角加速度或扫掠净空。
    const double slew=max_yaw*16*dt;
    const double next=out_.yaw_dps+clamp(required-out_.yaw_dps,-slew,slew);
    if(std::abs(required-yaw)>std::max(25.,max_yaw*.25)) {
        speed*=clamp((std::abs(yaw)+25)/std::max(25.,std::abs(required)),.15,1.);out_.reason="yaw_tracking";
    }
    if(error>40) {speed*=clamp((140-error)/100,.1,1.);out_.reason="path_error";}
    turn_lag_=std::abs(next-yaw)>std::max(25.,max_yaw*.25)?turn_lag_+dt:0;
    if(ey<=0 || turn_lag_>.8) {out_.stage=RouteStage::Fault;out_.reason="route_turn_not_following";out_.speed_mps=out_.yaw_dps=0;out_.allow_black=false;return out_;}
    out_.speed_limit_mps=speed;
    out_.speed_mps+=clamp(speed-out_.speed_mps,-route_.decel_mps2*dt,route_.accel_mps2*dt);
    out_.yaw_dps=clamp(next,-max_yaw,max_yaw);
    return out_;
}
}
