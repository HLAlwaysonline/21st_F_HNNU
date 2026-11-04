// 无硬件：短时IMU缺采、持续失效停车、恢复后显式重启；PWM仅写内存。
#include "cruise_control.hpp"
#include <cassert>
#include <iostream>
#include <limits>
namespace {
cruise::Input sample(std::uint64_t now) {
    cruise::Input in;in.vision_valid=in.imu_valid=true;in.vision_ns=in.imu_ns=now;return in;
}
}
int main() {
    using namespace cruise;
    Config config;config.gyro_z_sign=-1;
    int left=0,right=0;
    RemoteSession session(config,true,[&](int l,int r){left=l;right=r;});
    const std::uint64_t start=1000000000ULL;
    session.step(sample(start),start);assert(!session.arm(start));
    for(unsigned ms=5;ms<=50;ms+=5) {
        auto in=sample(start+ms*1000000ULL);in.imu_ns=start; // 读错/无新数据不能刷新原样本时刻。
        in.gyro_z_dps=(ms%2?1.0:-1.0); // ±1度/秒的小波动本身不是通信失效。
        const auto out=session.step(in,start+ms*1000000ULL);
        assert(out.status==Status::Ready && session.motor_state(start+ms*1000000ULL).mode==MotorMode::Cruise);
    }
    auto now=start+51000000;auto in=sample(now);in.imu_ns=start;
    assert(session.step(in,now).status==Status::BadImu);assert(!left && !right);
    assert(session.motor_state(now).mode==MotorMode::Stopped);
    assert(session.arm(now)); // 失效尚未恢复时继续拒绝启用。
    now+=5000000;session.step(sample(now),now);
    assert(!left && !right && session.motor_state(now).mode==MotorMode::Stopped); // 新数据不能自动恢复动力。
    assert(!session.arm(now));now+=5000000;session.step(sample(now),now);
    assert(left>0 && right>0); // 同一会话手动启动成功，不需要重启程序。
    now+=51000000;assert(session.step(sample(now),now).status==Status::BadPeriod);
    assert(!left && !right);now+=5000000;session.step(sample(now),now);
    assert(!session.arm(now));now+=5000000;session.step(sample(now),now);assert(left>0 && right>0);
    in=sample(now+5000000);in.gyro_z_dps=std::numeric_limits<double>::quiet_NaN();
    assert(session.step(in,now+5000000).status==Status::BadImu && !left && !right);
    std::cout<<"PASS 50ms bounded IMU hold, noise, persistent loss stop, fresh-data manual restart, period limit and NaN stop\n";
}
