#include "cruise_diagnostic.hpp"
#include <cassert>
#include <chrono>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <iostream>
#include <fstream>
#include <limits>
#include <thread>
#include <unistd.h>
#include <cstdlib>
int main(int argc,char** argv) {
    using namespace cruise_diag;
    cruise::Config config;config.gyro_z_sign=-1;cruise::Controller control(config);
    cruise::Input input;input.vision_valid=input.imu_valid=true;
    input.vision_ns=input.imu_ns=1000000000;input.left_mps=.02;
    Recorder recorder;Sample good;good.seq=1;good.ns=input.imu_ns;good.left_period=100000;
    good.left_mps=input.left_mps;good.output=control.step(input,input.imu_ns);good.status=int(good.output.status);
    assert(good.status==0);recorder.publish(good);
    input.vision_ns=input.imu_ns+=5000000;input.left_mps=8;
    Sample fault=good;fault.seq=2;fault.ns=input.imu_ns;fault.left_mps=input.left_mps;fault.left_period=1;
    fault.output=control.step(input,input.imu_ns);fault.status=int(fault.output.status);
    assert(fault.status==5 && !fault.output.left_pwm && !fault.output.right_pwm);recorder.publish(fault);
    auto later=good;later.seq=3;recorder.publish(later);
    auto snapshot=recorder.snapshot();assert(snapshot.latest.seq==3 && snapshot.fault[5].seq==2 && snapshot.before[5].seq==1);
    fault.seq=4;recorder.publish(fault);assert(recorder.snapshot().fault[5].seq==2); // 原始故障不被后续覆盖。
    Sample io=good;io.seq=5;io.status=8;io.read_mask=0;std::strcpy(io.error.data(),"I2C error, read\nfailed");recorder.publish(io);
    const auto line=encode('F',io,2000000000);assert(line.find("I2C error  read failed")!=std::string::npos);
    Recorder recovering;auto ready=good;ready.seq=20;ready.imu_result=0;recovering.publish(ready);
    auto missed=ready;missed.seq=21;missed.imu_result=2;missed.read_mask=14;
    missed.motor.mode=cruise::MotorMode::Cruise;std::strcpy(missed.error.data(),"I2C transient error");
    recovering.publish(missed);auto recovered=ready;recovered.seq=22;recovering.publish(recovered);
    assert(recovering.snapshot().fault[8].seq==21 && recovering.snapshot().fault[8].status==0);
    assert(recovering.snapshot().before[8].seq==20); // 不中断控制的短暂读错也必须留证据。
    int master=posix_openpt(O_RDWR|O_NOCTTY|O_NONBLOCK);assert(master>=0 && !grantpt(master) && !unlockpt(master));
    {
        Serial observer(recorder);assert(observer.start(ptsname(master)));
        std::string data;char buffer[4096];
        for(int i=0;i<100;++i) {
            const auto n=read(master,buffer,sizeof(buffer));if(n>0)data.append(buffer,n);
            if(data.find("DIAG1,F,2,")!=std::string::npos && data.find("DIAG1,F,5,")!=std::string::npos)break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        assert(data.find("DIAG1,HEADER,")!=std::string::npos && data.find("DIAG1,B,1,")!=std::string::npos);
        assert(data.find("DIAG1,F,2,")!=std::string::npos && data.find("DIAG1,F,5,")!=std::string::npos);
        if(argc==2) {std::ofstream saved(argv[1]);saved<<data;assert(saved);}
        // 接收到数据与观察线程确认发送不在同一时刻；等下一轮发送确认。
        for(int i=0;i<100 && recorder.snapshot().fault[5].seq;++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        assert(!recorder.snapshot().fault[5].seq);
        // 填满PTY发送缓存，接收端不读时仍不能让采样等待UART。
        const int clogged=open(ptsname(master),O_WRONLY|O_NOCTTY|O_NONBLOCK);assert(clogged>=0);
        std::memset(buffer,'x',sizeof(buffer));while(write(clogged,buffer,sizeof(buffer))>0) {}
        assert(errno==EAGAIN || errno==EWOULDBLOCK);close(clogged);
        for(int i=0;i<10000;++i) {later.seq=100+i;recorder.publish(later);}
        // 观察线程发送完成后清槽，后续启动/运行故障还能再次锁存。
        later.status=0;later.seq=20000;recorder.publish(later);
        fault.seq=20001;fault.mode_before=2;recorder.publish(fault);
        assert(recorder.snapshot().fault[5].seq==20001);
        recorder.acknowledge(5,2);assert(recorder.snapshot().fault[5].seq==20001);
    }
    close(master);std::cout<<"PASS actual encoder fault, first-fault latch, previous sample, async PTY framing and no motor command path\n";
}
