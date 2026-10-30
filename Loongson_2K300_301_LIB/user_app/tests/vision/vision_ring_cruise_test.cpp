#include "vision_debug_server.hpp"
#include "cruise_profiles.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>

namespace {
std::string reply(int fd,const char* text=nullptr) {
    if(text) {const std::string s=std::string(text)+'\n';assert(send(fd,s.data(),s.size(),MSG_NOSIGNAL)==ssize_t(s.size()));}
    std::string s;char c;while(recv(fd,&c,1,0)==1 && c!='\n')s+=c;
    assert(!s.empty());return s;
}
int connect_debug() {
    const int fd=socket(AF_INET,SOCK_STREAM,0);assert(fd>=0);
    timeval timeout{2,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(8091);a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    assert(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))==0);
    assert(reply(fd)=="BOARDVISION 5");return fd;
}
}
int main() {
    using namespace cruise;
    Config config;config.gyro_z_sign=-1;config.schedule.enabled=true;
    Profiles profiles;profiles.current.control=config;profiles.gears[0]={true,profiles.current};
    auto calibrated=profiles.current;
    calibrated.control.target_mps=.83;
    assert(!change_profiles(profiles,ProfileAction::Save,2,profiles.revision,calibrated));
    assert(!change_profiles(profiles,ProfileAction::Select,1,profiles.revision,calibrated));
    assert(!change_profiles(profiles,ProfileAction::Select,2,profiles.revision,calibrated));
    config=profiles.current.control;
    std::atomic<int> left{0},right{0};std::atomic<std::uint64_t> now{1000000000};
    RemoteSession session(config,true,[&](int l,int r) {left=l;right=r;});
    Input in;in.vision_valid=in.imu_valid=in.ring_vision=true;
    const auto tick=[&] {
        now+=5000000;in.vision_ns=in.imu_ns=now.load();return session.step(in,now);
    };
    const auto arm=[&] {
        const auto& c=profiles.current.control;
        return session.arm(now,c.target_mps,c.max_turn_mps,c.turn.kp,
            c.left_limit,c.right_limit,c.turn.kd,c.speed,c.schedule,true);
    };
    assert(session.motor_state(now).target_mps==.83); // 停车时回读配置，不冒充轮速。
    tick();assert(!arm());tick();
    assert(std::abs((session.motor_state(now).left_target_mps+session.motor_state(now).right_target_mps)*.5-.83)<1e-6);
    assert(session.motor_state(now).ring_cruise && left>0 && right>0);
    assert(!session.configure(config)); // 行驶时不能热改参数。
    session.stop();
    auto edited=profiles.current;
    edited.control.target_mps=.97;edited.control.max_turn_mps=.07;
    edited.control.turn.kp=4.5;edited.control.turn.kd=.12;
    edited.control.schedule.kp_high=8;
    edited.control.speed={12000,6000,0};
    edited.control.left_limit=1100;edited.control.right_limit=900;
    assert(!change_profiles(profiles,ProfileAction::Update,0,profiles.revision,edited));
    assert(profiles.gears[1].values.control.target_mps==.83); // 不必另存二档，直接跟随遥控已应用值。
    assert(session.configure(profiles.current.control));
    assert(session.motor_state(now).target_mps==.97);
    tick();assert(!arm());const auto updated=tick();
    assert(updated.target_mps==.97 && updated.max_turn_mps==.07);
    assert(updated.turn_kp==4.5 && updated.turn_kd==.12);
    assert(left==1100 && right==900); // 复用修改后的速度PID与左右限幅。
    in.vision_valid=false;assert(tick().status==Status::VisionGrace && session.motor_state(now).ring_cruise);
    in.vision_valid=true;tick();assert(session.motor_state(now).ring_cruise);
    in.vision_valid=false;
    for(unsigned i=0;i<100;++i) {tick();if(i%20==0 && i<90)assert(!session.ring_heartbeat(now));}
    assert(left==0 && right==0 && !session.motor_state(now).ring_cruise);
    in.vision_valid=true;tick();assert(left==0 && right==0); // 中线恢复不能复活。
    assert(session.ring_heartbeat(now));assert(!arm());tick();
    in.ring_vision=false;tick();assert(left==0 && right==0);
    assert(arm()); // 普通视觉不能启动环岛。
    in.ring_vision=true;tick();assert(!arm());
    for(int n=0;n<103;++n)tick(); // 不续心跳，即使视觉仍新鲜也必须停。
    assert(left==0 && right==0 && !session.motor_state(now).ring_cruise);
    assert(!arm());
    for(int n=0;n<150;++n) {tick();if(n%20==0)assert(!session.ring_heartbeat(now));}
    assert(session.motor_state(now).ring_cruise);session.stop();
    for(int fault=0;fault<4;++fault) {
        tick();assert(!arm());
        now+=5000000;in.vision_ns=in.imu_ns=now;
        auto bad=in;
        if(fault==0)bad.vision_predicted=true;
        if(fault==1)bad.vision_ns=now-101000000;
        if(fault==2)bad.imu_valid=false;
        session.step(bad,now,fault!=3);
        assert(left==0 && right==0 && !session.motor_state(now).ring_cruise);
        tick();assert(left==0 && right==0);
    }

    // 真实TCP8091→运行层命令→现有控制器/PWM门控，不链接硬件驱动。
    std::atomic<bool> running{true},opened{false};
    vision::DebugServer server(running,"/dev/null",[&] {return session.motor_state(now);},[&](RingDriveAction a)->const char* {
        if(a==RingDriveAction::Open) {opened=true;return nullptr;}
        if(a==RingDriveAction::Close || a==RingDriveAction::Stop) {
            session.stop();if(a==RingDriveAction::Close)opened=false;return nullptr;
        }
        if(a==RingDriveAction::Keep)return session.ring_heartbeat(now);
        return opened?arm():"ring_inactive";
    });
    assert(server.start());int fd=connect_debug();
    auto s=reply(fd,"RING_OPEN");assert(s.find("\"supported\":true")!=std::string::npos && opened);
    assert(s.find("\"speed_mps\":0.97")!=std::string::npos);
    assert(session.motor_state(now).mode==MotorMode::Stopped);
    assert(reply(fd,"RING_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos);
    const auto req=server.ring_request();vision::RingDebugFrame frame;
    frame.result.guidance.result.valid=frame.result.guidance.result.target_found=true;
    frame.result.guidance.result.timestamp_ms=std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    auto path=server.ring_path(frame,req.revision);
    assert(path.valid && path.ring_debug);
    assert(!server.ring_path(frame,req.revision+1).valid); // 参数版本旧帧不能上车。
    assert(reply(fd,"RING_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos);
    server.ring_path(frame,req.revision);
    s=reply(fd,"RING_CRUISE 1");assert(s.find("\"running\":true")!=std::string::npos);tick();
    assert(left>0 && right>0);
    s=reply(fd,"RING_CRUISE 0");assert(s.find("\"running\":false")!=std::string::npos && left==0 && right==0);
    assert(reply(fd,"RING_CRUISE 1").find("\"running\":true")!=std::string::npos);tick();
    assert(reply(fd,"RING_CLOSE")=="RING_CLOSED 2" && left==0 && right==0 && !opened);
    assert(!server.ring_path(frame,req.revision).valid);
    reply(fd,"RING_OPEN");
    assert(reply(fd,"RING_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos);
    server.ring_path(frame,server.ring_request().revision);
    reply(fd,"RING_CRUISE 1");tick();close(fd);
    for(int n=0;n<50 && opened;++n)std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(!opened && left==0 && right==0);
    fd=connect_debug();reply(fd,"RING_OPEN");
    assert(session.motor_state(now).mode==MotorMode::Stopped); // 重连不自动启动。
    close(fd);running=false;
    std::cout<<"PASS ring shared gear2/current speed/PID/limits, TCP start/stop/close/disconnect, current source/revision, loss-no-resume, 500ms lease\n";
}
