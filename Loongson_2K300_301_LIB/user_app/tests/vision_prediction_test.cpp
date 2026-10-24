#include "vision_guidance.hpp"
#include "cruise_control.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace
{
using namespace vision;
struct Frame { cv::Mat image; StartLine start; GuidancePath path; };
Frame scan(int offset, int far_y, std::uint64_t frame, std::uint64_t time, int target=53)
{
    Frame f;
    f.image=cv::Mat(120,160,CV_8UC1,cv::Scalar(0));
    f.image.colRange(40+offset,121+offset).setTo(255);
    auto config=camera_debug_config(); config.lookahead=92-target;
    f.start=find_start_line(f.image,config.bottom_skip,config.min_width);
    BorderTrace l,r; trace_borders(f.image,f.start,l,r,far_y);
    const auto lp=process_border(l,f.image.size()),rp=process_border(r,f.image.size());
    const auto observed=make_road_trace(l,r,lp,rp,f.start,160,config,25);
    const std::vector<BorderTurn> corners; const std::vector<CornerType> types;
    f.path=select_guidance_path(f.image,f.start,observed,{},
        {l,lp,corners,types},{r,rp,corners,types},{},{},config,frame,time,25);
    return f;
}
}
int main()
{
    using namespace vision;
    auto config=camera_debug_config(); config.lookahead=39;
    GuidancePredictor predictor;
    auto first=scan(0,25,1,1000),second=scan(2,25,2,1040),shortened=scan(4,69,3,1080);
    assert(first.path.result.valid && second.path.result.valid);
    assert(!shortened.path.result.valid && shortened.path.center.back().y==69);
    predictor.update(first.image,first.start,{},config,first.path,25);
    predictor.update(second.image,second.start,{},config,second.path,25);
    const auto primed=predictor;
    const auto prefix=shortened.path.center;
    const auto saved=shortened.image.clone();
    predictor.update(shortened.image,shortened.start,{},config,shortened.path,25);
    assert(shortened.path.result.valid && shortened.path.result.source==PathSource::TrendPrediction);
    assert(shortened.path.result.target_y==53 && shortened.path.center.back()==cv::Point2f(84,53));
    assert(shortened.path.center.size()==prefix.size()+16 &&
        std::equal(prefix.begin(),prefix.end(),shortened.path.center.begin()));
    assert(!shortened.path.result.left_visible && !shortened.path.result.right_visible &&
        shortened.path.result.road_width==0 && cv::norm(saved,shortened.image,cv::NORM_INF)==0);
    for(int gap:{20,21}) {
        auto p=primed; auto f=scan(4,53+gap,3,1080);
        p.update(f.image,f.start,{},config,f.path,25);
        assert(f.path.result.valid); // 不再限制20行。
    }
    for(int bad:{kRoadBlack,kRoadInvalid}) for(int x:{84,85}) {
        auto p=primed; auto f=scan(4,69,3,1080);
        const auto before=f.path.center; f.image.at<unsigned char>(61,x)=bad;
        p.update(f.image,f.start,{},config,f.path,25);
        assert(!f.path.result.valid && f.path.center==before); // 整段通过前不提交部分预测。
    }
    for(int fault=0;fault<7;++fault) {
        auto p=primed; auto f=scan(4,69,3,1080);
        CrossStraightPath cross;
        if(fault==0) f.path.center.clear();
        if(fault==1) f.path.result.frame=2;
        if(fault==2) f.path.result.timestamp_ms=1039;
        if(fault==3) { cross.candidate=true; cross.reason=CrossReason::NoUpper; }
        if(fault==4) cross.phase=CrossPhase::ExitRecovery;
        if(fault==5) f.path.reason="CROSS_WAIT";
        if(fault==6) f.path.center.back().x=std::numeric_limits<float>::quiet_NaN();
        p.update(f.image,f.start,cross,config,f.path,25);
        assert(!f.path.result.valid);
    }
    GuidancePredictor cold;
    auto one=second, missing=scan(4,69,3,1080);
    cold.update(one.image,one.start,{},config,one.path,25);
    cold.update(missing.image,missing.start,{},config,missing.path,25);
    assert(missing.path.result.valid); // 不依赖两帧可靠偏差，使用当前中线。
    for(std::uint64_t dt:{11,33,79,101}) {
        GuidancePredictor p; auto a=scan(0,25,1,1000),b=scan(2,25,2,1000+dt);
        auto c=scan(4,69,3,1000+2*dt);
        p.update(a.image,a.start,{},config,a.path,25);
        p.update(b.image,b.start,{},config,b.path,25);
        p.update(c.image,c.start,{},config,c.path,25);
        assert(c.path.result.valid);
        if(c.path.result.valid) assert(c.path.result.center_x2==168); // 按时间差，不写死相机FPS。
    }
    auto changed=scan(4,69,3,1080,50); auto changed_config=config; changed_config.lookahead=42;
    auto reset=primed; reset.update(changed.image,changed.start,{},changed_config,changed.path,25);
    assert(changed.path.result.valid && changed.path.result.target_y==50); // 当前几何不沿用旧目标历史。
    auto held=primed;
    std::uint64_t frame=2;
    for(std::uint64_t time=1080;time<=1540;time+=20) {
        auto f=scan(4,69,++frame,time);
        held.update(f.image,f.start,{},config,f.path,25);
        assert(f.path.result.valid); // 可显示本帧外推，但不会更新控制侧的可靠基准。
    }
    auto complete=scan(4,25,3,1080); const auto full_center=complete.path.center;
    auto restored=primed; restored.update(complete.image,complete.start,{},config,complete.path,25);
    assert(complete.path.result.source==PathSource::ObservedPair && complete.path.center==full_center);
    // 与板端运行入口相同的来源映射：预测有当前时间，但只能驱动VisionGrace。
    cruise::Config cc; cc.gyro_z_sign=1;
    cruise::Controller controller(cc);
    const auto control_input=[](const VisionResult& result,std::uint64_t now) {
        cruise::Input in; in.vision_valid=result.valid;
        in.vision_predicted=result.source==PathSource::TrendPrediction;
        in.vision_ns=result.timestamp_ms*1000000; in.deviation_px=control_deviation_px(result);
        in.imu_valid=true; in.imu_ns=now; return in;
    };
    controller.step(control_input(second.path.result,1040000000),1040000000);
    for(std::uint64_t time=1045000000;time<1080000000;time+=5000000)
        controller.step(control_input(second.path.result,time),time);
    const auto controlled=controller.step(control_input(shortened.path.result,1080000000),1080000000);
    assert(controlled.status==cruise::Status::VisionGrace && controlled.target_yaw_dps==16 &&
        controlled.vision_loss_deadline_ns==1540000000);
    for(std::uint64_t time=1085000000;time<=1540000000;time+=5000000)
    {
        auto in=control_input(shortened.path.result,time); in.vision_ns=time;
        const auto output=controller.step(in,time);
        if(time<1540000000) assert(output.status==cruise::Status::VisionGrace &&
            output.vision_loss_deadline_ns==1540000000);
        else assert(output.status==cruise::Status::BadVision && !output.left_pwm && !output.right_pwm);
    }
    cruise::Controller unprimed(cc);
    assert(unprimed.step(control_input(shortened.path.result,1080000000),1080000000).status==cruise::Status::BadVision);
    std::cout<<"PASS: spatial center extension, black/identity gates, non-refreshing 500ms control deadline\n";
}
