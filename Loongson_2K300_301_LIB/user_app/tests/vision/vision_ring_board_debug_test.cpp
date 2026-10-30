#include "vision_debug_server.hpp"
#include <opencv2/imgproc.hpp>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cassert>
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>

namespace {
std::string line(int fd) {
    std::string s;char c;
    while(recv(fd,&c,1,0)==1 && c!='\n')s+=c;
    assert(!s.empty());return s;
}
void send_text(int fd,const std::string& s) {
    const auto value=s+'\n';assert(send(fd,value.data(),value.size(),0)==static_cast<ssize_t>(value.size()));
}
int connect_debug() {
    const int fd=socket(AF_INET,SOCK_STREAM,0);assert(fd>=0);
    timeval timeout{2,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(8091);
    assert(inet_pton(AF_INET,"127.0.0.1",&a.sin_addr)==1);
    assert(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))==0);
    assert(line(fd)=="BOARDVISION 5");return fd;
}
}
int main() {
    using namespace vision;
    std::atomic<bool> running{true},autonomous{false};
    DebugServer server(running,"/dev/null",[&] {
        cruise::MotorState m;m.mode=autonomous?cruise::MotorMode::Cruise:cruise::MotorMode::Manual;return m;
    });
    assert(server.start());int fd=connect_debug();
    send_text(fd,"RING_OPEN");const auto opened=line(fd);
    assert(opened.find("RING_CONFIG 2 ")==0 && opened.find("\"p_exit_margin\":18")!=std::string::npos);
    assert(ring_tuning_keys().size()==21 && opened.find("\"a_near_y\":65")!=std::string::npos);
    assert(opened.find("confirm_7")==std::string::npos && opened.find("turn_arc_mm")==std::string::npos);
    auto bounds=RingPatchTuning{};
    const auto defaults=ring_tuning_json(bounds);
    for(auto key:ring_tuning_keys()) {
        int maximum=0;assert(ring_tuning_parameter(bounds,key,maximum));
        assert(!set_ring_tuning_parameter(bounds,key,maximum+1));
        assert(!set_ring_tuning_parameter(bounds,key,0));
    }
    assert(!set_ring_tuning_parameter(bounds,"p_exit_margin",2));
    assert(!set_ring_tuning_parameter(bounds,"confirm_7",80));
    assert(ring_tuning_json(bounds)==defaults);
    assert(!set_ring_tuning_parameter(bounds,"a_near_y",24));
    const auto request=server.ring_request();assert(request.active);
    std::ostringstream legacy;legacy<<"RING_SET 2 27 6 18";
    for(auto key:ring_tuning_keys())if(std::string(key)!="a_near_y") {
        int maximum=0;legacy<<' '<<*ring_tuning_parameter(bounds,key,maximum);
    }
    send_text(fd,legacy.str());assert(line(fd)=="ERR ring_range");
    assert(server.ring_request().revision==request.revision); // 旧20字段请求不能错位应用。
    const auto normal=server.config();
    RingDebugProcessor processor;
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    cv::Mat road(120,160,CV_8UC1,cv::Scalar(0));road(cv::Rect(30,25,101,68)).setTo(255);
    const auto saved=road.clone();
    auto result=processor.update(road,request.config,request.tuning,H,inverse,123,45678,25);
    assert(!result.result.active() && !result.result.guidance.center.empty());
    assert(result.result.guidance.result.valid && result.result.guidance.result.target_y==55);
    assert(cv::norm(road,saved,cv::NORM_INF)==0);
    server.publish_ring(result,request.revision);
    send_text(fd,"RING_GET");const auto state=line(fd);
    assert(state.find("RING 2 ")==0 && state.find("\"source\":\"board\"")!=std::string::npos);
    assert(state.find("\"frame\":123,\"timestamp_ms\":45678")!=std::string::npos);
    assert(state.find("\"side\":\"none\"")!=std::string::npos);
    assert(state.find("\"p_held\":false")!=std::string::npos && state.find("\"outer_points\":0")!=std::string::npos);
    assert(state.find("\"V\":[-1,-1]")!=std::string::npos && state.find("\"IB\"")==std::string::npos);
    assert(ring_debug_json(result,false).find("\"source\":\"offline\"")!=std::string::npos);
    send_text(fd,"RING_SET 1 27 7 19 80");assert(line(fd)=="ERR ring_version");
    assert(server.ring_request().revision==request.revision);
    std::ostringstream command;command<<"RING_SET 2 27 7 19";
    auto tuning=request.tuning;tuning.p_exit_margin=6;
    for(auto key:ring_tuning_keys()) {int maximum=0;command<<' '<<*ring_tuning_parameter(tuning,key,maximum);}
    send_text(fd,command.str());assert(line(fd).find("RING_CONFIG 2 ")==0);
    auto changed=server.ring_request();
    assert(changed.active && changed.revision==request.revision+1 && changed.tuning.p_exit_margin==6);
    assert(changed.config.min_width==7 && changed.config.max_shift==19);
    assert(server.config().min_width==normal.min_width && server.config().max_shift==normal.max_shift);
    server.publish_ring(result,request.revision); // 旧版本结果禁止回显成新参数结果。
    send_text(fd,"RING_GET");assert(line(fd)=="RING_WAIT 2");
    send_text(fd,"RING_SET 2 27 7 19 80");assert(line(fd)=="ERR ring_range");
    send_text(fd,"RING_SET 2 -2147483648 7 19 80");assert(line(fd)=="ERR ring_range");
    assert(server.ring_request().revision==changed.revision);
    send_text(fd,"RING_CLOSE");assert(line(fd)=="RING_CLOSED 2");assert(!server.ring_request().active);
    autonomous=true;send_text(fd,"RING_OPEN");assert(line(fd)=="ERR ring_autonomous");
    assert(!server.ring_request().active);autonomous=false;
    send_text(fd,"RING_OPEN");assert(line(fd).find("RING_CONFIG 2 ")==0);
    close(fd);
    for(int i=0;i<100 && server.ring_request().active;++i)std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(!server.ring_request().active);
    fd=connect_debug();send_text(fd,"RING_OPEN");line(fd);
    const int replacement=connect_debug();assert(!server.ring_request().active);close(fd);fd=replacement;
    send_text(fd,"RING_OPEN");line(fd);
    std::this_thread::sleep_for(std::chrono::milliseconds(2050));
    assert(!server.ring_request().active);
    send_text(fd,"RING_GET");assert(line(fd)=="ERR ring_inactive");
    close(fd);running=false;
    std::cout<<"PASS: board computation/telemetry, atomic tuning, ordinary-config isolation, revision, manual allowed, cruise refused, close/disconnect/replacement/lease release\n";
}
