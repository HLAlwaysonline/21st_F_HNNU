// 原生：g++ -std=c++14 -pthread -Iuser_app/communication -Iuser_app/control -Iuser_app/hardware
// tests/communication/vofa_test.cpp communication/vofa.cpp control/cruise_control.cpp -o <Data>/vofa_test
#include "vofa.hpp"
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>

namespace
{
float value(const vofa::Frame& frame, unsigned channel)
{
    const auto* p=frame.data()+channel*4;
    const std::uint32_t bits=std::uint32_t(p[0]) | (std::uint32_t(p[1])<<8) |
        (std::uint32_t(p[2])<<16) | (std::uint32_t(p[3])<<24);
    float out; std::memcpy(&out,&bits,4); return out;
}
int connect_to(std::uint16_t port)
{
    const int fd=socket(AF_INET,SOCK_STREAM,0); assert(fd>=0);
    sockaddr_in address{}; address.sin_family=AF_INET; address.sin_port=htons(port);
    address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    assert(connect(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address))==0);
    timeval timeout{1,0}; setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    return fd;
}
vofa::Frame receive(int fd)
{
    vofa::Frame frame;
    // 故意逐字节读取，验证TCP分段没有改变36字节帧内容。
    for(auto& byte:frame) assert(recv(fd,&byte,1,0)==1);
    assert(frame[32]==0 && frame[33]==0 && frame[34]==0x80 && frame[35]==0x7f);
    return frame;
}
}
int main()
{
    cruise::MotorState state; state.control_age_ms=0;
    state.left_target_mps=.25; state.left_mps=-.125;
    state.right_target_mps=.5; state.right_mps=-.25;
    state.left_calculated_pwm=1000; state.right_calculated_pwm=-1000;
    state.left_pwm=900; state.right_pwm=-800;
    vofa::Frame frame; assert(vofa::encode(state,frame));
    const float expected[]={.25f,-.125f,.5f,-.25f,1000,900,-1000,-800};
    for(unsigned i=0;i<8;++i) assert(value(frame,i)==expected[i]);
    assert(frame[0]==0 && frame[1]==0 && frame[2]==0x80 && frame[3]==0x3e);
    state.control_age_ms=21; assert(!vofa::encode(state,frame)); state.control_age_ms=0;
    state.left_mps=std::numeric_limits<double>::quiet_NaN(); assert(!vofa::encode(state,frame));
    state.left_mps=std::numeric_limits<double>::infinity(); assert(!vofa::encode(state,frame));
    state.left_mps=-.125;

    // 真实会话快照：只联调的计算PWM非零，实际提交必须为0；停车不能留旧PWM。
    cruise::Config config; config.gyro_z_sign=1;
    int written_left=0,written_right=0;
    cruise::RemoteSession session(config,false,[&](int l,int r){written_left=l;written_right=r;});
    std::uint64_t now=1000000000;
    cruise::Input in; in.vision_valid=in.imu_valid=true; in.vision_ns=in.imu_ns=now;
    session.step(in,now);
    assert(!session.speed_test(now,.3,config.speed));
    now+=5000000; in.vision_ns=in.imu_ns=now;
    const auto calculated=session.step(in,now);
    auto sample=session.motor_state(now);
    assert(sample.left_calculated_pwm==calculated.left_pwm && sample.left_calculated_pwm>0);
    assert(sample.left_pwm==0 && sample.right_pwm==0 && written_left==0 && written_right==0);
    assert(vofa::encode(sample,frame) && value(frame,4)>0 && value(frame,5)==0);
    assert(!vofa::encode(session.motor_state(now+21000000),frame));
    session.stop(); sample=session.motor_state(now);
    assert(sample.left_calculated_pwm==0 && sample.right_calculated_pwm==0);
    assert(sample.left_target_mps==0 && sample.left_pwm==0);
    assert(!session.arm_manual(5000,5000)); assert(!session.manual_drive(400,-300,now));
    now+=50000000; in.vision_ns=in.imu_ns=now; session.step(in,now);
    sample=session.motor_state(now);
    assert(sample.age_ms==50 && sample.control_age_ms==0); // 手动心跳不是控制采样时间。
    assert(vofa::encode(sample,frame)); session.stop();

    std::atomic<bool> fresh{false}; std::atomic<int> phase{0};
    {
        vofa::Server server([&] {
            auto data=state; data.control_age_ms=fresh.load()?0:21;
            data.left_target_mps=phase.load()? .75 : .25; return data;
        });
        assert(server.start(0)); assert(server.port()!=0); assert(!server.start());
        vofa::Server occupied([&]{return state;}); assert(!occupied.start(server.port()));
        int fd=connect_to(server.port());
        pollfd event{fd,POLLIN,0}; assert(poll(&event,1,40)==0); // 陈旧数据不发送。
        fresh.store(true);
        for(int i=0;i<5;++i) assert(value(receive(fd),0)==.25f);
        const char commands[]="ARM\nDRIVE 1 5000 5000\n";
        assert(send(fd,commands,sizeof(commands)-1,MSG_NOSIGNAL)==static_cast<ssize_t>(sizeof(commands)-1));
        assert(value(receive(fd),5)==900); // 没有把收到的字节解释为控制指令。
        phase.store(1);
        bool updated=false;
        for(int i=0;i<20 && !updated;++i) updated=value(receive(fd),0)==.75f;
        assert(updated);
        // 多余连接不能挤掉正在显示波形的VOFA；原连接继续输出。
        int replacement=connect_to(server.port()); char rejected;
        assert(recv(replacement,&rejected,1,0)==0);
        assert(value(receive(fd),0)==.75f);
        close(replacement); shutdown(fd,SHUT_RDWR); close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        fd=connect_to(server.port()); assert(value(receive(fd),0)==.75f); close(fd);
    }
    vofa::Server invalid({}); assert(!invalid.start());
    std::cout<<"PASS: 8ch JustFloat, coherent PWM snapshot, stale/NaN guards, TCP read-only/reconnect\n";
}
