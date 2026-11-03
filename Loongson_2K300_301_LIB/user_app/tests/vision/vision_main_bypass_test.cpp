#include "vision_main_bypass.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <fstream>
int main(int argc,char** argv) {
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
    { // 真正启动链复现：底座已到行，普通路径被挡，停车时必须先提供可核验绕行路径。
        MainBypassProcessor stopped;auto enabled=config;enabled.enabled=true;
        auto blocked=frame;blocked.ring.guidance.result.valid=false;
        auto quiet=motor;quiet.mode=MotorMode::Stopped;quiet.control_age_ms=0;quiet.yaw_valid=true;
        const auto ready=stopped.update(image,{},blocked,H,inverse,enabled,quiet,1,1000);
        assert(ready.path.valid && ready.path.board_route.valid); // 旧版在这里拒绝巡航，负压预启动随后停止。
        assert(ready.stage==MainBypassStage::Ready && ready.projected[0] && ready.projected[3]);
        const auto stable=stopped.update(image,{},blocked,H,inverse,enabled,quiet,2,1020);
        assert(stable.path.board_route.token==ready.path.board_route.token); // 启动前不逐帧换令牌。
        cv::Mat overlay;cv::cvtColor(image,overlay,cv::COLOR_GRAY2BGR);draw_main_bypass(overlay,ready,25,92);
        for(const auto& color:{cv::Vec3b(255,255,0),cv::Vec3b(255,0,255),cv::Vec3b(0,165,255)}) {
            int count=0;for(int y=25;y<=92;++y)for(int x=0;x<160;++x)count+=overlay.at<cv::Vec3b>(y,x)==color;
            assert(count>0);
        }
        Config c;c.gyro_z_sign=1;RemoteSession actual(c,true,[](int l,int r){assert(!l && !r);});
        Input sample;sample.vision_valid=ready.path.valid;sample.board_route=ready.path.board_route;
        sample.imu_valid=true;sample.vision_ns=sample.imu_ns=1000000000;
        actual.step(sample,1000000000);assert(!actual.arm(1000000000,.3,.3));
        quiet.mode=MotorMode::Cruise;quiet.route.token=ready.path.board_route.token;
        quiet.route.stage=RouteStage::Drive;quiet.route.target=1;
        auto executing=stopped.update(image,{},blocked,H,inverse,enabled,quiet,3,1040);
        assert(executing.stage==MainBypassStage::Following && executing.target==1);
        quiet.route.target=2;quiet.route.y=20;
        executing=stopped.update(image,{},blocked,H,inverse,enabled,quiet,4,1060);
        assert(executing.target==2 && executing.points[3].y>ready.points[3].y); // 按真实位姿移动点位。
    }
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
    { // 触发行之前：保留此前有效路线，当前底座黑块不应造成普通视觉启动死锁。
        MainBypassProcessor approach;auto far=frame;far.board.current.box.y=45;
        auto good=far;good.board.observed=good.board.confirmed=false;
        good.ring.guidance.center={{79.5f,92.f},{81.5f,61.f},{83.f,25.f}};
        good.ring.guidance.result.deviation_x2=4;
        MotorState m;m.mode=MotorMode::Stopped;m.yaw_valid=true;m.control_age_ms=0;
        approach.update(image,camera_debug_config(),good,H,inverse,config,m,1,1000);
        far.ring.guidance.result.valid=false;
        auto held=approach.update(image,camera_debug_config(),far,H,inverse,config,m,2,1020);
        assert(held.path.valid && !held.path.board_route.valid && held.path.board_route.continuous);
        assert(held.path.deviation_x2==4 && held.approach_line==good.ring.guidance.center);
        m.mode=MotorMode::Cruise;approach.update(image,camera_debug_config(),far,H,inverse,config,m,3,1040);
        far.board.observed=false;
        assert(approach.update(image,camera_debug_config(),far,H,inverse,config,m,4,1060).path.board_route.stop);
    }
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
    // 弯道只见单边且有正常转向偏差，白区核验通过仍应持续接回普通巡航。
    lane.source=PathSource::LeftNormal;lane.left_visible=lane.right_visible=false;lane.road_width=0;lane.deviation_x2=30;
    for(int i=0;i<32;++i)active=tick();
    assert(active.stage==MainBypassStage::Cooldown && !active.path.board_route.valid);
    frame.board.observed=true;for(int i=0;i<60;++i)assert(tick().stage==MainBypassStage::Cooldown);
    frame.board.observed=false;for(int i=0;i<52;++i)active=tick();
    assert(active.stage==MainBypassStage::Watching);
    lane.source=PathSource::ObservedPair;lane.left_visible=lane.right_visible=true;lane.road_width=30;lane.deviation_x2=0;
    frame.board.observed=true;frame.board.id=2;active=tick();assert(active.path.board_route.token!=route.token);
    motor.route.token=active.path.board_route.token;motor.route.stage=RouteStage::Done;lane.valid=false;
    active=tick();assert(active.stage==MainBypassStage::Recover && active.path.valid && !active.path.board_route.lane_valid);
    for(int i=0;i<210;++i)active=tick();
    assert(active.stage==MainBypassStage::Fault && !active.path.valid); // 永久无道路仍有界停车。
    lane.valid=true;assert(tick().stage==MainBypassStage::Fault); // 故障锁定，不能自己恢复行驶。
    motor.mode=MotorMode::Stopped;assert(tick().stage==MainBypassStage::Fault);
    ++config.revision;assert(tick().stage==MainBypassStage::Watching); // 停车后重新应用才复位，故障原因不闪退。
    motor.mode=MotorMode::Cruise;config.right=true;++config.revision;active=tick();
    assert(active.stage==MainBypassStage::Fault && !active.path.board_route.valid); // 主程序只接左绕。
    config.right=false;++config.revision;active=tick();assert(active.path.board_route.valid);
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
    in.board_route=route;in.board_route.lane_valid=false;output=step();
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
    // P3后300ms仍无正常道路：必须保持同一巡航许可，按终点切线纠偏而非立刻停车。
    const double return_heading=output.route.heading_deg;
    for(int i=0;i<60;++i) {
        in.left_mps=in.right_mps=output.target_mps;in.gyro_z_dps=output.target_yaw_dps;
        output=step();assert(output.status==Status::Ready && output.target_mps>0);
    }
    assert(session.motor_state(time).mode==MotorMode::Cruise);
    assert(std::abs(output.route.heading_deg-route.final_heading_deg)<std::abs(return_heading-route.final_heading_deg));
    in.board_route.lane_valid=true;
    for(int i=0;i<400;++i) {in.left_mps=in.right_mps=output.target_mps;in.gyro_z_dps=output.target_yaw_dps;output=step();assert(output.status==Status::Ready);}
    assert(std::abs(output.target_mps-1.5)<.001 && std::abs(output.target_yaw_dps)<.001);
    in.board_route={};assert(step().status==Status::Ready); // 交回普通循迹不能被“路线消失”保护误停。
    in.board_route.stop=true;step();assert(lp==0 && rp==0 && session.motor_state(time).mode==MotorMode::Stopped);
    // 相同真实控制会话再次执行，终点后永久缺路：必须有界停止且实际PWM归零。
    in.board_route={};in.left_mps=in.right_mps=1;in.gyro_z_dps=0;step();
    assert(!session.arm(time,1.5,1.5));in.board_route=route;in.board_route.lane_valid=false;
    output=step();bool recovered=false;
    for(int i=0;i<1000 && session.motor_state(time).mode==MotorMode::Cruise;++i) {
        in.left_mps=in.right_mps=output.target_mps;in.gyro_z_dps=output.target_yaw_dps;
        output=step();recovered|=output.route.stage==RouteStage::Done;
    }
    assert(recovered && session.motor_state(time).mode==MotorMode::Stopped && lp==0 && rp==0);
    assert(output.route.stage==RouteStage::Fault && std::string(output.route.reason)=="recovery_lane_missing");
    if(argc>=2) {
        std::ifstream input(argv[1],std::ios::binary);cv::Mat raw(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(raw.data),19200);assert(input);
        std::vector<cv::Point2f> corners;for(auto p:board::kGroundImageCorners)corners.emplace_back(p[0],p[1]);
        const auto matrix=make_ground_homography(corners,board::kGroundWidthMm,board::kGroundLengthMm,{160,120});
        cv::Mat inv;cv::invert(matrix,inv);MainPathProcessor main;MainBypassProcessor left;
        auto cfg=config;cfg.right=false;cfg.enabled=true;auto m=motor;m.mode=MotorMode::Stopped;m.control_age_ms=0;m.yaw_valid=true;
        m.left_mps=m.right_mps=0;m.route={};MainBypassResult observed;MainPathFrame current;
        for(int n=1;n<=20;++n) {
            current=main.update(raw,camera_debug_config(),matrix,inv,n,1000+n*20,25,{},left.busy(),true);
            observed=left.update(raw,camera_debug_config(),current,matrix,inv,cfg,m,n,1000+n*20);
        }
        std::cout<<"CURRENT_FRAME normal_valid="<<current.ring.guidance.result.valid<<" reason="<<current.ring.guidance.reason
                 <<" base="<<current.board.confirmed<<" bottom="<<current.board.current.box.br().y-1
                 <<" main_valid="<<observed.path.valid<<" stage="<<int(observed.stage)<<" reason="<<observed.reason<<'\n';
        if(current.board.confirmed) {
            auto at_row=cfg;at_row.near_y=current.board.current.box.br().y-1;++at_row.revision;
            const auto at_trigger=left.update(raw,camera_debug_config(),current,matrix,inv,at_row,m,21,1420);
            std::cout<<"FRAME_GEOMETRY_AT_ITS_ROW stage="<<int(at_trigger.stage)<<" reason="<<at_trigger.reason<<'\n';
            if(argc==3 && at_trigger.stage==MainBypassStage::Ready) {
                cv::Mat overlay;cv::cvtColor(raw,overlay,cv::COLOR_GRAY2BGR);draw_main_bypass(overlay,at_trigger,25,92);
                cv::Mat rgb;cv::cvtColor(overlay(cv::Rect(0,25,160,68)),rgb,cv::COLOR_BGR2RGB);
                std::ofstream picture(argv[2],std::ios::binary);picture<<"P6\n160 68\n255\n";
                picture.write(reinterpret_cast<const char*>(rgb.data),rgb.total()*rgb.elemSize());assert(picture);
            }
        }
    }
    std::cout<<"PASS left-only main bypass stopped preview/ARM, colored route, pose projection, moving entry, shared limits, P3 handover and fault stop\n";
}
