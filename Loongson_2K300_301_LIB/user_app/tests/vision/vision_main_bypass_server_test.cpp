#include "vision_debug_server.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cassert>
#include <iostream>
namespace {
std::string line(int fd,const std::string& request="") {
    if(!request.empty()) {auto text=request+'\n';assert(send(fd,text.data(),text.size(),MSG_NOSIGNAL)==ssize_t(text.size()));}
    std::string result;char c;while(recv(fd,&c,1,0)==1 && c!='\n')result+=c;
    assert(!result.empty());return result;
}
}
int main() {
    using namespace vision;using namespace cruise;
    std::atomic<bool> running{true};MotorState motor;motor.control_age_ms=0;
    DebugServer server(running,"/dev/null",[&]{return motor;});assert(server.start());
    int fd=socket(AF_INET,SOCK_STREAM,0);assert(fd>=0);timeval timeout{2,0};
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(8091);addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    assert(connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0);assert(line(fd)=="BOARDVISION 5");
    assert(!server.main_bypass_config().enabled);
    const std::string enable="MAIN_BYPASS_SET 1 1 0 65 1 0.4 0.6 -290.252 90.704 -281.182 500.685 29.0252 703.862";
    assert(line(fd,enable).find("\"enabled\":true")!=std::string::npos);
    assert(server.main_bypass_config().revision==1 && server.main_bypass_config().pattern.points[1].x==-290.252);
    assert(line(fd,"BYPASS_OPEN")=="ERR main_bypass_enabled");
    assert(line(fd,"RING_OPEN")=="ERR main_bypass_enabled");
    assert(line(fd,enable+" extra")=="ERR main_bypass_range");
    assert(line(fd,"MAIN_BYPASS_SET 1 1 1 65 1 0.4 0.6 -290.252 90.704 -281.182 500.685 29.0252 703.862")=="ERR main_bypass_left_only");
    motor.mode=MotorMode::Cruise;
    assert(line(fd,enable)=="ERR main_bypass_stopped_required");
    assert(server.main_bypass_config().revision==1);
    motor.mode=MotorMode::Stopped;motor.control_age_ms=25;
    assert(line(fd,enable)=="ERR main_bypass_stopped_required");
    motor.control_age_ms=0;
    assert(line(fd,"MAIN_BYPASS_SET 1 0 0 65 1 0.4 0.6 0 0 0 0 0 0").find("\"enabled\":false")!=std::string::npos);
    assert(line(fd,"BYPASS_OPEN").find("BYPASS_CONFIG 5 ")==0);
    assert(line(fd,enable)=="ERR main_bypass_debug_busy");
    assert(line(fd,"BYPASS_CLOSE")=="BYPASS_CLOSED 5");
    assert(line(fd,enable).find("\"enabled\":true")!=std::string::npos);
    line(fd,"GET"); // STATE
    assert(line(fd).find("PATH 5 ")==0);assert(line(fd).find("SYSTEM 1 ")==0);
    assert(line(fd).find("CAMERA 1 ")==0);assert(line(fd).find("MOTION 1 ")==0);
    const auto telemetry=line(fd);assert(telemetry.find("\"target_yaw_dps\":")!=std::string::npos && telemetry.find("\"measured_yaw_dps\":")!=std::string::npos);
    close(fd);running=false;
    std::cout<<"PASS loopback main bypass default-off, template apply, stopped/freshness and debug ownership gates, read-only telemetry\n";
}
