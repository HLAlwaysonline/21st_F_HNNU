#include "vision_main_bypass.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <iostream>
int main() {
    using namespace vision;using namespace cruise;
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));image(cv::Rect(65,25,30,68)).setTo(255);
    image(cv::Rect(75,65,10,6)).setTo(0);
    const cv::Mat H=(cv::Mat_<double>(3,3)<<20,0,-1600,0,20,0,0,0,1);cv::Mat inverse;cv::invert(H,inverse);
    MainPathFrame frame;frame.start={true,92,65,94};
    auto& lane=frame.ring.guidance.result;lane.valid=lane.target_found=true;lane.source=PathSource::ObservedPair;lane.target_y=55;
    lane.left_visible=lane.right_visible=true;lane.road_width=30;
    frame.board.observed=frame.board.confirmed=true;frame.board.id=1;frame.board.current.box={75,65,10,6};
    MainBypassConfig config;config.revision=1;config.pattern.speed_mps=1;
    config.pattern.points={{{0,0},{-290.252,90.704},{-281.182,500.685},{29.0252,703.862}}};
    MotorState motor;motor.mode=MotorMode::Cruise;
    MainBypassProcessor machine;std::uint64_t ms=1000,number=1;
    auto tick=[&] {ms+=20;return machine.update(image,{},frame,H,inverse,config,motor,number++,ms);};
    assert(!tick().path.board_route.valid); // 默认关闭。
    {
        MainBypassProcessor approach;auto prep=config;prep.enabled=true;
        auto far=frame;far.board.current.box.y=45;auto moving=motor;
        moving.left_mps=moving.right_mps=moving.target_mps=1.5;
        const auto preparing=approach.update(image,{},far,H,inverse,prep,moving,1,1000);
        assert(preparing.path.board_route.continuous && !preparing.path.board_route.valid && preparing.path.valid);
        const auto too_fast=approach.update(image,{},frame,H,inverse,prep,moving,2,1020);
        assert(too_fast.stage==MainBypassStage::Fault && too_fast.path.board_route.stop);
        Config base;base.gyro_z_sign=1;base.target_mps=1.5;Controller controller(base);
        Input input;input.vision_valid=input.imu_valid=true;input.left_mps=input.right_mps=1.5;
        input.board_route=preparing.path.board_route;
        std::uint64_t time=1000000000;double previous=1.5;
        for(int i=0;i<200;++i) {
            time+=5000000;input.vision_ns=input.imu_ns=time;
            const auto output=controller.step(input,time);
            assert(output.status==Status::Ready && output.target_mps<=previous && previous-output.target_mps<=.003001);
            previous=output.target_mps;
        }
        assert(std::abs(previous-1)<.001);
    }
    config.enabled=true;++config.revision;motor.mode=MotorMode::Stopped;assert(!tick().path.board_route.valid);
    motor.mode=MotorMode::Cruise;lane.deviation_x2=8;auto active=tick();
    assert(active.stage==MainBypassStage::Following && active.path.board_route.continuous && !active.path.board_debug);
    auto route=active.path.board_route;assert(route.valid && std::abs(route.points[0].y-270)<.001);
    assert(route.lane_deviation_px==control_deviation_px(lane) && route.lane_deviation_px==8);
    lane.deviation_x2=0;route.lane_deviation_px=0;
    frame.board.observed=false;assert(tick().path.board_route.token==route.token); // 离场后按里程继续，不因漏底座重规划。
    motor.route.token=route.token;motor.route.stage=RouteStage::Done;motor.target_mps=1.5;
    motor.left_target_mps=motor.right_target_mps=1;
    assert(tick().stage==MainBypassStage::Recover);
    for(int i=0;i<40;++i)assert(tick().stage==MainBypassStage::Recover); // 不能在速度斜坡中途跳回1.5。
    motor.left_target_mps=motor.right_target_mps=1.5;
    for(int i=0;i<32;++i)active=tick();
    assert(active.stage==MainBypassStage::Cooldown && !active.path.board_route.valid);
    frame.board.observed=true;for(int i=0;i<60;++i)assert(tick().stage==MainBypassStage::Cooldown);
    frame.board.observed=false;for(int i=0;i<52;++i)active=tick();
    assert(active.stage==MainBypassStage::Watching);
    frame.board.observed=true;frame.board.id=2;active=tick();assert(active.path.board_route.token!=route.token);
    motor.route.token=active.path.board_route.token;motor.route.stage=RouteStage::Done;lane.valid=false;
    active=tick();assert(active.stage==MainBypassStage::Fault && !active.path.valid);
    lane.valid=true;assert(tick().stage==MainBypassStage::Fault); // 故障锁定，不能自己恢复行驶。
    motor.mode=MotorMode::Stopped;assert(tick().stage==MainBypassStage::Fault);
    ++config.revision;assert(tick().stage==MainBypassStage::Watching); // 停车后重新应用才复位，故障原因不闪退。
    motor.mode=MotorMode::Cruise;config.right=true;++config.revision;active=tick();
    assert(active.path.board_route.valid && active.path.board_route.points[1].x>0);
    motor.route.token=active.path.board_route.token;motor.route.stage=RouteStage::Fault;motor.route.reason="route_off_path";
    motor.mode=MotorMode::Stopped;active=tick();assert(active.stage==MainBypassStage::Fault && active.path.board_route.stop);
    // 真实RemoteSession：普通巡航进入连续路线，无独立调试心跳，P3后不解除动力许可。
    Config driving;driving.gyro_z_sign=1;driving.target_mps=1.5;driving.max_turn_mps=1.5;
    int lp=0,rp=0;RemoteSession session(driving,true,[&](int l,int r){lp=l;rp=r;});
    Input in;in.vision_valid=in.imu_valid=true;in.left_mps=in.right_mps=1.5;std::uint64_t time=1000000000;
    auto step=[&] {time+=5000000;in.vision_ns=in.imu_ns=time;return session.step(in,time);};
    step();assert(!session.arm(time,1.5,1.5));step();
    in.board_route=route;in.board_route.lane_valid=true;
    auto output=step();assert(output.route.speed_mps>1.49 && output.route.target==1); // 不从0起步。
    session.stop();in.board_route={};in.left_mps=in.right_mps=1;step();assert(!session.arm(time,1.5,1.5));
    in.board_route=route;in.board_route.lane_valid=true;output=step();
    assert(session.motor_state(time).route.allow_black);
    bool done=false;
    for(int i=0;i<8000;++i) {
        in.left_mps=in.right_mps=output.target_mps;in.gyro_z_dps=output.target_yaw_dps;
        output=step();
        if(output.status!=Status::Ready)std::cerr<<"step="<<i<<" reason="<<output.route.reason<<" point="<<output.route.target<<" error="<<output.route.cross_track_mm<<" pose="<<output.route.x<<","<<output.route.y<<","<<output.route.heading_deg<<" status="<<int(output.status)<<'\n';
        assert(output.status==Status::Ready && std::abs(lp)<=5000 && std::abs(rp)<=5000);
        if(output.route.stage==RouteStage::Done) {done=true;break;}
    }
    assert(done && session.motor_state(time).mode==MotorMode::Cruise && !session.motor_state(time).board_cruise);
    for(int i=0;i<400;++i) {in.gyro_z_dps=output.target_yaw_dps;output=step();assert(output.status==Status::Ready);}
    assert(std::abs(output.target_mps-1.5)<.001 && std::abs(output.target_yaw_dps)<.001);
    in.board_route={};assert(step().status==Status::Ready); // 交回普通循迹不能被“路线消失”保护误停。
    in.board_route.stop=true;step();assert(lp==0 && rp==0 && session.motor_state(time).mode==MotorMode::Stopped);
    std::cout<<"PASS main bypass opt-in, current-road alignment, mirrored template, moving entry, shared PID/limits, continuous P3 handover, cooldown and fault zero-output\n";
}
