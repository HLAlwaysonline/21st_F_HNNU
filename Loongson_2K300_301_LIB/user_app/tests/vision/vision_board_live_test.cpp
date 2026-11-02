#include "vision_debug_server.hpp"
#include <opencv2/imgproc.hpp>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cassert>
#include <fstream>
#include <iostream>
#include <cmath>
namespace {
std::string reply(int fd,const char* text=nullptr) {
    if(text) {const auto s=std::string(text)+'\n';assert(send(fd,s.data(),s.size(),MSG_NOSIGNAL)==ssize_t(s.size()));}
    std::string s;char c;while(recv(fd,&c,1,0)==1 && c!='\n')s+=c;
    assert(!s.empty());return s;
}
std::uint64_t clock_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}
int main(int argc,char** argv) {
    using namespace vision;using namespace cruise;
    assert(argc==2);std::ifstream input(argv[1],std::ios::binary);assert(input);
    std::vector<cv::Mat> frames;
    for(;;) {
        cv::Mat im(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(im.data),19200);if(!input)break;
        im.rowRange(0,25).setTo(0);im.rowRange(93,120).setTo(0);frames.push_back(im);
    }
    assert(frames.size()==117);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},{92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;cv::invert(H,inverse);
    int valid_bypass[2]={0,0};
    for(bool mirrored:{false,true})for(int width:{0,100}) {
        BoardLiveTuning tuning;tuning.vehicle_width_mm=width;tuning.margin_mm=5;
        tuning.direction=mirrored?BoardDirection::Right:BoardDirection::Left;
        cv::Mat current_H=H,current_inverse=inverse;
        if(mirrored) {
            const cv::Mat image_flip=(cv::Mat_<double>(3,3)<<-1,0,159,0,1,0,0,0,1);
            const cv::Mat ground_flip=(cv::Mat_<double>(3,3)<<-1,0,0,0,1,0,0,0,1);
            current_H=ground_flip*H*image_flip;cv::invert(current_H,current_inverse);
        }
        BoardLiveProcessor engine;
        for(int n=0;n<117;++n) {
            const auto saved=frames[n].clone();
            auto image=frames[n].clone();if(mirrored)cv::flip(frames[n],image,1);
            const auto f=engine.update(image,camera_debug_config(),tuning,current_H,current_inverse,n+1,1+std::llround(n*1000/9.79),25);
            assert(cv::countNonZero(saved!=frames[n])==0);
            if(!width && f.state.phase>=BoardDebugPhase::Approach && f.state.phase<=BoardDebugPhase::Alongside)
                assert(!f.path.result.valid);
            if(width && f.path.result.valid && f.path.result.source==(mirrored?PathSource::RightNormal:PathSource::LeftNormal))++valid_bypass[mirrored];
            if(f.state.phase==BoardDebugPhase::Complete || f.state.phase==BoardDebugPhase::Uncertain ||
                f.state.phase==BoardDebugPhase::Return)
                assert(!f.path.result.valid);
        }
    }
    std::cout<<"measured valid left / mirror right test frames "<<valid_bypass[0]<<'/'<<valid_bypass[1]<<'\n';
    assert(valid_bypass[0]>0 && valid_bypass[1]>0); // 检查路线确实可输出，而非用永久无效实现停车。
    Config config;config.gyro_z_sign=1;
    int left=0,right=0;std::uint64_t now=1000000000;
    RemoteSession session(config,true,[&](int l,int r) {left=l;right=r;});
    Input in;in.vision_valid=in.imu_valid=in.board_vision=true;
    const auto tick=[&] {now+=5000000;in.vision_ns=in.imu_ns=now;return session.step(in,now);};
    const auto arm=[&] {return session.arm(now,.3,.3,3,5000,5000,0,{2000,4000,0},{},false,true);};
    tick();assert(!arm());tick();assert(session.motor_state(now).board_cruise && !session.motor_state(now).ring_cruise && left>0);
    in.vision_valid=false;tick();assert(!left && !right && !session.motor_state(now).board_cruise);
    in.vision_valid=true;tick();assert(!left && !right); // 不自动恢复。
    assert(!arm());in.board_vision=false;tick();assert(!left && !right);assert(arm());
    in.board_vision=true;tick();assert(!arm());
    for(int i=0;i<103;++i)tick();
    assert(!left && !right && !session.motor_state(now).board_cruise);
    tick();assert(!arm());in.vision_predicted=true;tick();assert(!left && !right);
    in.vision_predicted=false;tick();
    std::atomic<bool> running{true},opened{false};
    DebugServer server(running,"/dev/null",[&] {return session.motor_state(now);},{},[&](RingDriveAction action)->const char* {
        if(action==RingDriveAction::Open) {opened=true;return nullptr;}
        if(action==RingDriveAction::Close || action==RingDriveAction::Stop) {
            session.stop();if(action==RingDriveAction::Close)opened=false;return nullptr;
        }
        if(action==RingDriveAction::Keep)return session.ring_heartbeat(now);
        return opened?arm():"inactive";
    });
    assert(server.start());const int fd=socket(AF_INET,SOCK_STREAM,0);assert(fd>=0);
    timeval timeout{2,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(8091);addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    assert(connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0);assert(reply(fd)=="BOARDVISION 5");
    assert(reply(fd,"BYPASS_OPEN").find("BYPASS_CONFIG 5 ")==0 && opened);
    assert(reply(fd,"BYPASS_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos);
    assert(reply(fd,"BYPASS_SET 5 85 20 84 220 600 100 5 45 20 30 20 160 400 600 0 0")=="ERR bypass_range");
    assert(reply(fd,"BYPASS_SET 5 65 20 84 220 600 100 5 45 20 30 20 160 400 600 0 0").find("BYPASS_CONFIG 5 ")==0);
    BoardLiveFrame f;
    f.path.result.valid=f.path.result.target_found=true;f.path.result.timestamp_ms=clock_ms();
    f.path.result.source=PathSource::ObservedPair;f.path.result.frame=1;
    assert(reply(fd,"BYPASS_SET 1 65 20 84 220 600 100 5 0")=="ERR bypass_syntax");
    assert(reply(fd,"BYPASS_SET 5 65 20 84 220 600 190 5 45 20 30 20 160 400 600 0 1").find("BYPASS_CONFIG 5 ")==0);
    assert(!server.board_path(f,server.board_request().revision).valid);
    assert(reply(fd,"BYPASS_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos);
    assert(reply(fd,"BYPASS_SET 5 65 20 84 220 600 100 5 45 20 30 20 160 400 600 0 0").find("BYPASS_CONFIG 5 ")==0);
    const auto req=server.board_request();
    assert(server.board_path(f,req.revision).board_debug);
    assert(!server.board_path(f,req.revision+1).valid);
    assert(reply(fd,"BYPASS_CRUISE 1").find("\"reason\":\"vision\"")!=std::string::npos);
    server.board_path(f,req.revision);tick();
    assert(reply(fd,"BYPASS_CRUISE 1").find("\"running\":true")!=std::string::npos);tick();assert(left>0);
    assert(reply(fd,"BYPASS_SET 5 65 20 84 220 600 100 5 45 20 30 20 160 400 600 0 0")=="ERR bypass_running");
    reply(fd,"BYPASS_CRUISE 0");assert(!left && !right);
    f.path.result.timestamp_ms=clock_ms();server.board_path(f,req.revision);
    reply(fd,"BYPASS_CRUISE 1");tick();close(fd);
    for(int i=0;i<100 && opened;++i)std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(!opened && !left && !right);running=false;
    std::cout<<"PASS bypass real-image path/width gate, immediate invalid/source/prediction/heartbeat stop, TCP revision/start/stop/disconnect\n";
}
