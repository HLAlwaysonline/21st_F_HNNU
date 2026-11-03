#include "board_route.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
namespace {
constexpr double pi=3.14159265358979323846;
double distance(cruise::RoutePoint p,cruise::RoutePoint a,cruise::RoutePoint b) {
    const double x=b.x-a.x,y=b.y-a.y,l=x*x+y*y;
    const double t=l?std::max(0.,std::min(1.,((p.x-a.x)*x+(p.y-a.y)*y)/l)):0;
    return std::hypot(p.x-a.x-t*x,p.y-a.y-t*y);
}
}
int main() {
    using namespace cruise;
    for(double configured_yaw:{45.,180.,720.,1000.})for(bool right:{false,true})for(double lag:{0.,.15,.3})for(double speed:{.16,1.})for(double yaw_cap:{25.,75.}) {
        BoardRouteCommand r;r.valid=true;r.token=1;r.arrival_forward_mm=270;r.speed_mps=speed;r.final_heading_deg=3.5;
        r.points={{{0,270},{-290,361},{-281,771},{29,974}}};
        if(right) {for(auto& p:r.points)p.x=-p.x;r.final_heading_deg=-3.5;}
        BoardRouteFollower follower;BoardRouteFeedback f;double v=0,w=0,peak=0,error=0;
        int ticks=0;
        for(;ticks<9000;++ticks) {
            f=follower.update(r,.005,w,v,v,1.25,configured_yaw);
            const double h=f.heading_deg*pi/180;
            const RoutePoint p{f.x+270*std::sin(h),f.y+270*std::cos(h)};
            double nearest=1e9;
            for(int j=1;j<4;++j)nearest=std::min(nearest,distance(p,r.points[j-1],r.points[j]));
            if(f.stage==RouteStage::Drive)error=std::max(error,nearest);
            const double alpha=lag?std::min(1.,.005/lag):1.;
            v+=(f.speed_mps-v)*alpha;w+=(std::max(-yaw_cap,std::min(yaw_cap,f.yaw_dps))-w)*alpha;peak=std::max(peak,v);
            assert(f.speed_mps<=speed && f.lookahead_mm>=40 && f.lookahead_mm<=250 && std::abs(f.yaw_dps)<=configured_yaw+1e-9 && f.yaw_limit_dps==configured_yaw);
            if(f.stage==RouteStage::Done || f.stage==RouteStage::Fault)break;
        }
        std::cout<<"configured_yaw="<<configured_yaw<<" right="<<right<<" speed="<<speed<<" lag="<<lag<<" yaw_cap="<<yaw_cap<<" peak="<<peak<<" max_front_error_mm="<<error
                 <<" stage="<<int(f.stage)<<" time="<<ticks*.005<<std::endl;
        assert(f.stage==RouteStage::Done && error<65);
        if(speed==1)assert(peak>.2); // 不能靠固定退回0.16m/s伪装成自适应限速。
    }
    { // 转向完全失效时，不可继续前冲；故障输出和黑路许可都归零。
        BoardRouteCommand r;r.valid=true;r.token=2;r.arrival_forward_mm=270;r.speed_mps=1;
        r.points={{{0,270},{-290,361},{-281,771},{29,974}}};
        BoardRouteFollower follower;BoardRouteFeedback f;double v=0;int ticks=0;
        for(;ticks<1000;++ticks) {
            f=follower.update(r,.005,0,v,v,1.25,720);v=f.speed_mps;
            if(f.stage==RouteStage::Fault)break;
        }
        assert(f.stage==RouteStage::Fault && ticks<400 && f.y<80 && !f.speed_mps && !f.yaw_dps && !f.allow_black);
        std::cout<<"PASS blocked turn stops at "<<f.y<<"mm reason="<<f.reason<<std::endl;
    }
    { // 足够长的直段可以加至设定上限，接近P3须提前降速，而非全程固定低速。
        BoardRouteCommand r;r.valid=true;r.token=3;r.arrival_forward_mm=270;r.speed_mps=1;
        r.points={{{0,270},{0,1500},{0,2700},{0,3900}}};
        BoardRouteFollower follower;BoardRouteFeedback f;double v=0,w=0,peak=0,look=0,arrival_speed=0;
        for(int i=0;i<9000;++i) {
            f=follower.update(r,.005,w,v,v,1.25,720);
            peak=std::max(peak,f.speed_mps);look=std::max(look,f.lookahead_mm);
            if(f.stage==RouteStage::Drive) {
                assert(f.speed_mps-v<=r.accel_mps2*.005+1e-9 && v-f.speed_mps<=r.decel_mps2*.005+1e-9);
                arrival_speed=f.speed_mps;
            }
            v=f.speed_mps;w=f.yaw_dps;
            if(f.stage==RouteStage::Done || f.stage==RouteStage::Fault)break;
        }
        assert(f.stage==RouteStage::Done && peak>.95 && peak<=1 && look>200 && arrival_speed<.05);
        std::cout<<"PASS straight peak="<<peak<<" lookahead="<<look<<" arrival_speed="<<arrival_speed<<std::endl;
    }
    { // 实际位移不服从限速、持续直冲时，偏差保护仍须停止输出。
        BoardRouteCommand r;r.valid=true;r.token=4;r.arrival_forward_mm=270;r.speed_mps=1;
        r.points={{{0,270},{-290,361},{-281,771},{29,974}}};
        BoardRouteFollower follower;BoardRouteFeedback f;
        for(int i=0;i<200;++i) {
            f=follower.update(r,.005,0,1,1,1.25,720);
            if(f.stage==RouteStage::Fault)break;
        }
        assert(f.stage==RouteStage::Fault && std::string(f.reason)=="route_off_path" && !f.allow_black && !f.speed_mps && !f.yaw_dps);
        std::cout<<"PASS runaway feedback stops on path error"<<std::endl;
    }
}
