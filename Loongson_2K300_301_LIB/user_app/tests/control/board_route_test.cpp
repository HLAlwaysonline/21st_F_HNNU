#include "board_route.hpp"
#include "cruise_control.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <algorithm>
#include <utility>
int main() {
    using namespace cruise;
    { // 冻结后留出鼠标点选时间：静止正负噪声不能累计成“车辆移动”。
        Config config;config.gyro_z_sign=1;
        RemoteSession quiet(config,false,[](int l,int r){assert(!l && !r);});
        Input input;input.vision_valid=input.imu_valid=true;std::uint64_t time=1000000000;
        auto sample=[&](double rate) {time+=5000000;input.vision_ns=input.imu_ns=time;input.gyro_z_dps=rate;quiet.step(input,time);};
        sample(0);const auto frozen_epoch=quiet.motor_state(time).motion_epoch;
        for(int i=0;i<18000;++i)sample(i%2?1.:-1.);
        assert(quiet.motor_state(time).motion_epoch==frozen_epoch);
        for(int i=0;i<18000;++i)sample(.03);
        assert(quiet.motor_state(time).motion_epoch==frozen_epoch);
        std::uint32_t seed=1;
        for(int i=0;i<18000;++i) {
            seed=1664525u*seed+1013904223u;
            sample((double(seed)/4294967296.0*2-1)+.03);
        }
        assert(quiet.motor_state(time).motion_epoch==frozen_epoch);
        for(int i=0;i<700;++i)sample(.3);
        assert(quiet.motor_state(time).motion_epoch>frozen_epoch && quiet.motor_state(time).motion_source==MotionSource::Gyro); // 低速持续转动仍使旧图失效。
    }
    { // SDK库值±1并非1m/s；停车正反抖动不应整流成位移。
        Config config;config.gyro_z_sign=1;
        RemoteSession quiet(config,false,[](int l,int r){assert(!l && !r);});
        Input input;input.vision_valid=input.imu_valid=true;std::uint64_t time=1000000000;
        const auto sample=[&] {time+=5000000;input.vision_ns=input.imu_ns=time;quiet.step(input,time);};
        sample();const auto frozen=quiet.motor_state(time).motion_epoch;
        for(int i=0;i<18000;++i) {
            input.left_mps=wheel_speed_mps(i%2?1:-1,512,-1);
            input.right_mps=wheel_speed_mps(i%2?-1:1,512,1);
            sample();
        }
        assert(quiet.motor_state(time).motion_epoch==frozen);
        std::uint32_t seed=7;
        for(int i=0;i<18000;++i) {
            seed=1664525u*seed+1013904223u;
            input.left_mps=wheel_speed_mps(int(seed%3)-1,512,-1);
            input.right_mps=wheel_speed_mps(int((seed>>8)%3)-1,512,1);sample();
        }
        assert(quiet.motor_state(time).motion_epoch==frozen);
        for(int i=0;i<18000;++i) {input.left_mps=.04448;input.right_mps=-.04448;sample();}
        assert(quiet.motor_state(time).motion_epoch==frozen); // 噪声带内偏向单侧也不漂移。
        input.left_mps=.06;input.right_mps=-.06;
        assert(std::abs(quiet.motor_state(time).left_position_mm)<.23);
        assert(std::abs(quiet.motor_state(time).right_position_mm)<.23);
        assert(quiet.motor_state(time).motion_age_ms>=90000);
        for(int i=0;i<20;++i)sample();
        assert(quiet.motor_state(time).motion_epoch>frozen); // 两轮反向也要识别实际移动。
        const auto rotated=quiet.motor_state(time).motion_epoch;
        input.right_mps=0;for(int i=0;i<20;++i)sample();
        assert(quiet.motor_state(time).motion_epoch>rotated); // 单侧轮动不可被两轮平均掩盖。
        assert(quiet.motor_state(time).motion_age_ms<200);
    }
    BoardRouteCommand route;route.valid=true;route.token=1;route.arrival_forward_mm=270;
    route.points={{{0,270},{-141.421,411.421},{-141.421,711.421},{0,852.842}}};
    BoardRouteFollower cropped;
    const auto first=cropped.update(route,.005,0,0,0,.3,75);
    assert(first.target==1 && first.y==0); // P0在裁切下沿，不能先让车轴再直走27cm。
    for(bool right:{false,true})for(double end:{0.,25.,-25.})for(double slope:{0.,.1,-.1}) {
        auto r=route;r.final_heading_deg=end;r.arrival_slope=slope;
        if(right)for(auto& p:r.points)p.x=-p.x;
        BoardRouteFollower machine;double v=0,yaw=0;int visited=1;
        BoardRouteFeedback f;int previous_target=0;double previous_speed=0,previous_yaw=0;bool final_seen=false;
        for(int i=0;i<9000;++i) {
            f=machine.update(r,.005,yaw,v,v,.3,75);
            assert(f.stage!=RouteStage::Fault && f.stage!=RouteStage::Align);visited|=1<<f.target;
            if(f.target!=previous_target || (f.stage==RouteStage::FinalAlign && !final_seen)) {
                const auto p=r.points[previous_target];const double h=f.heading_deg*3.14159265358979323846/180;
                const double x=(p.x-f.x)*std::cos(h)-(p.y-f.y)*std::sin(h);
                const double y=(p.x-f.x)*std::sin(h)+(p.y-f.y)*std::cos(h);
                assert(y-r.arrival_slope*x-r.arrival_forward_mm<=2.01);
                if(previous_target==1 || previous_target==2)assert(f.speed_mps>0); // 中间切换不停车。
                previous_target=f.target;
            }
            if(f.stage==RouteStage::FinalAlign)final_seen=true;
            if(f.stage==RouteStage::Drive)assert(std::abs(f.speed_mps-previous_speed)<=.003001);
            if(f.stage!=RouteStage::Done)assert(std::abs(f.yaw_dps-previous_yaw)<=.45001);
            previous_speed=f.speed_mps;previous_yaw=f.yaw_dps;
            v=f.speed_mps;yaw=f.yaw_dps;
            if(f.stage==RouteStage::Done)break;
        }
        assert(f.stage==RouteStage::Done && visited==15 && !f.allow_black);
        assert(std::hypot(f.x-r.points[3].x,f.y-r.points[3].y)>100); // 下沿到点时车轴仍在P3后方。
        assert(std::abs(f.heading_deg-end)<3 && !f.speed_mps && !f.yaw_dps);
        assert(machine.update({},.005,0,0,0,.3,75).stage==RouteStage::Done);
    }
    { // 连续路线到P3后：允许有界找路；不能只延迟一两帧后仍误停，也不能无限盲走。
        auto r=route;r.continuous=true;r.speed_mps=1;
        BoardRouteFollower follower;BoardRouteFeedback f;double v=1,w=0;
        for(int i=0;i<5000;++i) {
            f=follower.update(r,.005,w,v,v,1.5,360);v=f.speed_mps;w=f.yaw_dps;
            assert(f.stage!=RouteStage::Fault);
            if(f.stage==RouteStage::Done)break;
        }
        assert(f.stage==RouteStage::Done);
        for(double measured:{0.,2.}) {
            auto lost=follower;auto current=f;int ticks=0;
            for(;ticks<200 && current.stage!=RouteStage::Fault;++ticks)
                current=lost.update(r,.005,current.yaw_dps,measured,measured,1.5,360);
            assert(current.stage==RouteStage::Fault && !current.speed_mps && !current.yaw_dps && !current.allow_black);
            assert(std::string(current.reason)=="recovery_lane_missing");
            assert(ticks<=161 && (measured==0 || ticks<=41)); // 时间、里程任一到限均拒绝。
        }
    }
    auto run_speed=[&](const BoardRouteCommand& geometry,double speed,double ceiling) {
        auto r=geometry;r.speed_mps=speed;BoardRouteFollower follower;BoardRouteFeedback f;double v=0,w=0,peak=0;
        for(int i=0;i<9000;++i) {
            f=follower.update(r,.005,w,v,v,ceiling,75);v=f.speed_mps;w=f.yaw_dps;peak=std::max(peak,v);
            assert(f.stage!=RouteStage::Fault && v<=std::min(speed,ceiling)+1e-9);
            if(f.stage==RouteStage::Done)return std::make_pair(i*.005,peak);
        }
        assert(false);return std::make_pair(0.,0.);
    };
    const auto slow=run_speed(route,.10,.3),fast=run_speed(route,.24,.3),limited=run_speed(route,.24,.08);
    assert(fast.first<slow.first && fast.second>slow.second && limited.second<=.080001);
    auto screenshot=route;screenshot.points={{{0,270},{-290,361},{-281,771},{29,974}}};screenshot.final_heading_deg=3.5;
    assert(run_speed(screenshot,.24,.3).first<run_speed(screenshot,.16,.3).first);
    for(double yaw_limit:{45.,180.,1000.}) {
        // 通过真实巡航控制器检查已应用角速度上限；绕行不能再藏一层75°/s截断。
        Config normal;normal.gyro_z_sign=1;normal.max_yaw_dps=yaw_limit;
        normal.target_mps=.3;normal.turn={8,.0,.1};normal.max_turn_mps=.07;
        normal.left_limit=1100;normal.right_limit=900;normal.speed={12000,6000,0};
        normal.schedule.enabled=true;normal.schedule.kp_high=12;
        Controller controller(normal),ordinary(normal);Input in;in.vision_valid=in.imu_valid=in.board_vision=true;
        in.board_route=route;in.board_route.final_heading_deg=150;
        in.board_route.points={{{0,270},{0,290},{0,310},{0,330}}};
        double peak=0;std::uint64_t time=1000000000;
        for(int i=0;i<1500;++i) {
            time+=5000000;in.vision_ns=in.imu_ns=time;
            const auto out=controller.step(in,time);
            auto equivalent=in;equivalent.board_vision=false;equivalent.board_route={};
            equivalent.deviation_px=out.target_yaw_dps/normal.vision_gain;
            const auto standard=ordinary.step(equivalent,time);
            assert(out.status==Status::Ready && out.turn_kp==standard.turn_kp && out.turn_kd==.1 && out.max_turn_mps==.07);
            assert(std::abs(out.turn_mps-standard.turn_mps)<1e-9);
            assert(std::abs(out.target_yaw_dps)<=yaw_limit+1e-9 && std::abs(out.turn_mps)<=.07);
            assert(std::abs(out.left_pwm)<=1100 && std::abs(out.right_pwm)<=900);
            peak=std::max(peak,std::abs(out.target_yaw_dps));
            assert(out.route.yaw_limit_dps==yaw_limit);
            in.left_mps=in.right_mps=out.target_mps; // 本项只测指令限幅，故意保持航向为0。
        }
        assert(peak>std::min(yaw_limit,450.)-1);
    }
    for(double accel:{.1,.8}) {
        auto r=route;r.accel_mps2=accel;BoardRouteFollower follower;double v=0,w=0;
        for(int i=0;i<20;++i) {const auto f=follower.update(r,.005,w,v,v,.3,75);assert(f.speed_mps<=v+accel*.005+1e-9);v=f.speed_mps;w=f.yaw_dps;}
    }
    auto invalid=route;invalid.speed_mps=0;assert(!valid_board_route(invalid));
    invalid=route;invalid.accel_mps2=-1;assert(!valid_board_route(invalid));
    BoardRouteFollower speed_changed;speed_changed.update(route,.005,0,0,0,.3,75);
    auto edited=route;edited.speed_mps=.2;assert(speed_changed.update(edited,.005,0,0,0,.3,75).stage==RouteStage::Fault);
    BoardRouteFollower changed;changed.update(route,.005,0,0,0,.3,75);
    auto r=route;r.points[2].x+=1;
    assert(changed.update(r,.005,0,0,0,.3,75).stage==RouteStage::Fault);
    BoardRouteFollower timeout;BoardRouteFeedback f;
    for(int i=0;i<9002;++i)f=timeout.update(route,.005,0,0,0,.3,75);
    assert(f.stage==RouteStage::Fault && !f.allow_black && !f.speed_mps);
    for(double dt:{0.,.021,-.005}) {BoardRouteFollower bad;assert(bad.update(route,dt,0,0,0,.3,75).stage==RouteStage::Fault);}
    Config c;c.gyro_z_sign=1;int left=0,right=0;std::uint64_t now=1000000000;
    RemoteSession session(c,true,[&](int l,int rr){left=l;right=rr;});
    Input in;in.vision_valid=in.imu_valid=in.board_vision=true;in.board_route=route;
    auto tick=[&] {now+=5000000;in.vision_ns=in.imu_ns=now;return session.step(in,now);};
    tick();assert(!left && !right && session.motor_state(now).route.stage==RouteStage::Idle);
    assert(session.arm(now,.3,.3,3,5000,5000,0,{2000,4000,0},{},false,false));
    tick();assert(!session.arm(now,.3,.3,3,5000,5000,0,{2000,4000,0},{},false,true));
    for(int i=0;i<20;++i)tick();
    assert(session.motor_state(now).route.allow_black && (left!=0 || right!=0));
    in.board_route.valid=false;tick();assert(!left && !right && !session.motor_state(now).board_cruise);
    in.board_route=route;tick();assert(!left && !right); // 不能自动恢复。
    assert(!session.arm(now,.3,.3,3,5000,5000,0,{2000,4000,0},{},false,true));
    in.board_vision=false;tick();assert(!left && !right && !session.motor_state(now).route.allow_black);
    session.stop();in.board_vision=true;in.board_route=route;in.left_mps=in.right_mps=in.gyro_z_dps=0;tick();
    assert(!session.arm(now,.3,.3,3,5000,5000,0,{2000,4000,0},{},false,true));
    for(int i=0;i<9000;++i) {
        if(i%20==0)assert(!session.ring_heartbeat(now));
        const auto out=tick();
        if(session.motor_state(now).route.stage==RouteStage::Done)break;
        in.left_mps=in.right_mps=out.target_mps;in.gyro_z_dps=out.target_yaw_dps;
    }
    assert(session.motor_state(now).route.stage==RouteStage::Done && !session.motor_state(now).board_cruise);
    assert(!left && !right && !session.motor_state(now).route.allow_black);
    tick();assert(!left && !right);
    const auto epoch=session.motor_state(now).motion_epoch;
    in.left_mps=in.right_mps=.06;in.gyro_z_dps=0;
    for(int i=0;i<20;++i)tick();
    assert(session.motor_state(now).motion_epoch>epoch); // 超过静止噪声带的持续轮动仍累计位移。
    std::cout<<"PASS route left/right, curved final headings, P0 axle offset, real-motion progression, timeout/change gates, scoped control and stop\n";
}
