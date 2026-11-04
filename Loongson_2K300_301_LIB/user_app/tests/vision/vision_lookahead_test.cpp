#include "vision_lookahead.hpp"
#include "vision_main_path.hpp"
#include "cruise_control.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

int main()
{
    using namespace vision;
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    image.colRange(20,141).setTo(255);
    StartLine start{true,92,60,100};
    auto config=camera_debug_config();
    assert(adaptive_lookahead_config(config) && config.lookahead==31);
    BorderTrace none;
    const std::vector<cv::Point2f> points;
    const std::vector<BorderTurn> turns;
    const std::vector<CornerType> types;
    const GuidanceBorder missing{none,points,turns,types};
    const auto trace=[](int slope, int last) {
        RoadTrace t;
        for(int y=92;y>=last;--y) {
            const int x=80+slope*std::max(0,61-y);
            t.left.emplace_back(x-20,y); t.right.emplace_back(x+20,y);
            t.center.emplace_back(x,y);
        }
        return t;
    };
    AdaptiveLookahead adaptive;
    CrossTracker tracker;
    CrossStraightPath cross;
    std::uint64_t frame=0;
    const auto run=[&](const cv::Mat& binary,const RoadTrace& t) {
        ++frame;
        auto p=adaptive.select(binary,start,t,tracker,cross,missing,missing,{},{},config,frame,frame*11,25);
        assert(p.result.target_y>=43 && p.result.target_y<=61);
        return p;
    };
    // 直线逐帧恢复43，前瞻不裁中线；目标变化不使用旧偏差。
    for(int y=60;y>=43;--y) {
        const auto p=run(image,trace(0,25));
        assert(p.result.valid && p.result.target_y==y && p.center.back().y==25);
    }
    const auto turn=run(image,trace(1,43));
    assert(turn.result.valid && turn.result.target_y==61);
    assert(run(image,trace(-1,43)).result.target_y==61); // 左右对称。
    assert(run(image,trace(0,25)).result.target_y==60);
    assert(run(image,trace(0,55)).result.target_y==61); // 远端中线不足。
    // trace仍报告远端时，实际白通道在58行中断：重新核验61可用，不越过黑区。
    for(int i=0;i<18;++i) run(image,trace(0,25));
    auto blocked=image.clone(); blocked.row(58).setTo(0);
    const auto near=run(blocked,trace(0,25));
    assert(near.result.valid && near.result.target_y==61 && near.center.back().y==59);
    for(int pixel:{kRoadBlack,kRoadInvalid}) {
        auto invalid=image.clone(); invalid.row(65).setTo(pixel);
        assert(!run(invalid,trace(0,25)).result.valid); // 61也不可达，不放宽保护。
    }
    // 真正的缺上角十字：同帧提取角点，不能用动态前瞻绕过未知出口。
    cv::Mat junction(120,160,CV_8UC1,cv::Scalar(0));
    junction.rowRange(50,120).colRange(60,101).setTo(255);
    junction.rowRange(50,69).setTo(255);
    const auto seed=find_start_line(junction,27,6);
    BorderTrace l,r; trace_borders(junction,seed,l,r,25);
    const auto lp=process_border(l,junction.size()),rp=process_border(r,junction.size());
    const auto lc=find_corner_candidates(calculate_border_turns(lp),true);
    const auto rc=find_corner_candidates(calculate_border_turns(rp),false);
    const auto lt=classify_corners(lp,lc),rt=classify_corners(rp,rc);
    const auto observed=make_road_trace(l,r,lp,rp,seed,160,config,25);
    CrossTracker jt; CrossStraightPath jc; AdaptiveLookahead ja;
    const auto refused=ja.select(junction,seed,observed,jt,jc,{l,lp,lc,lt},{r,rp,rc,rt},
        {},{},config,1,1000,25);
    assert(jc.candidate && jc.reason==CrossReason::NoUpper && !refused.result.valid);
    // 基础目标只作>2m/s启用门槛，幅度来自实测平均值；保留50ms/±7m/s边界。
    cruise::MotorState motor;
    motor.mode=cruise::MotorMode::Cruise; motor.control_age_ms=50;
    motor.left_mps=1.4; motor.right_mps=1.6; motor.target_mps=7;
    assert(std::abs(lookahead_speed_mps(motor)-1.5)<1e-9);
    for(double target:{0.0,1.99,2.0,7.01,std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        motor.target_mps=target; motor.left_mps=3; motor.right_mps=3;
        assert(lookahead_speed_mps(motor)==0); // 实测很快也不能绕过设置值门槛。
    }
    motor.target_mps=std::nextafter(2.0,3.0); motor.left_mps=1.4; motor.right_mps=1.6;
    assert(std::abs(lookahead_speed_mps(motor)-1.5)<1e-9); // 刚大于2即允许，幅度不读设置值。
    motor.control_age_ms=51; assert(lookahead_speed_mps(motor)==0);
    motor.control_age_ms=0;
    for(auto mode:{cruise::MotorMode::Stopped,cruise::MotorMode::Manual,
                   cruise::MotorMode::SpeedTest,cruise::MotorMode::YawTest}) {
        motor.mode=mode; assert(lookahead_speed_mps(motor)==0);
    }
    motor.mode=cruise::MotorMode::Cruise;
    motor.ring_cruise=true; assert(lookahead_speed_mps(motor)==0); motor.ring_cruise=false;
    motor.board_cruise=true; assert(lookahead_speed_mps(motor)==0); motor.board_cruise=false;
    motor.left_mps=std::numeric_limits<double>::quiet_NaN(); assert(lookahead_speed_mps(motor)==0);
    motor.left_mps=7.01; assert(lookahead_speed_mps(motor)==0);
    motor.left_mps=-1; motor.right_mps=-1; assert(lookahead_speed_mps(motor)==0);

    // 近端仍直，弯道仅出现在旧43行以远：高速目标必须先读到当前弯道。
    auto early_bend=trace(0,25);
    for(auto* line:{&early_bend.left,&early_bend.right,&early_bend.center})
        for(auto& p:*line) if(p.y<43) p.x+=(43-p.y)/2;
    const auto settled=[&](double speed,const RoadTrace& t,const cv::Mat& binary,int top=25) {
        AdaptiveLookahead a; CrossTracker ct; CrossStraightPath cp; GuidancePath out;
        for(unsigned i=1;i<=100;++i) {
            const int previous=out.result.target_y;
            out=a.select(binary,start,t,ct,cp,missing,missing,{},{},config,i,i*11,top,speed);
            if(i>1) assert(out.result.target_y>=previous-1); // 远看每帧最多1行。
        }
        return out;
    };
    const auto slow=settled(0.7,early_bend,image),fast=settled(1.5,early_bend,image);
    assert(slow.result.valid && slow.result.target_y==43 && slow.result.deviation_x2==0);
    assert(fast.result.valid && fast.result.target_y==35 && fast.result.deviation_x2==8);
    // 运行中把设置值降至2，下一帧必须清掉已积累的速度外扩。
    {
        AdaptiveLookahead a; CrossTracker ct; CrossStraightPath cp; GuidancePath p;
        motor.target_mps=2.1; motor.left_mps=1.5; motor.right_mps=1.5;
        for(unsigned i=1;i<=100;++i)
            p=a.select(image,start,early_bend,ct,cp,missing,missing,{},{},config,i,i*11,25,
                lookahead_speed_mps(motor));
        assert(p.result.valid && p.result.target_y==35);
        motor.target_mps=2.0;
        p=a.select(image,start,early_bend,ct,cp,missing,missing,{},{},config,101,1111,25,
            lookahead_speed_mps(motor));
        assert(p.result.valid && p.result.target_y==43);
        motor.target_mps=2.1;
        p=a.select(image,start,early_bend,ct,cp,missing,missing,{},{},config,102,1122,25,
            lookahead_speed_mps(motor));
        assert(p.result.valid && p.result.target_y>=42 && p.result.target_y<=43);
        for(unsigned i=103;i<=202;++i)
            p=a.select(image,start,early_bend,ct,cp,missing,missing,{},{},config,i,i*11,25,
                lookahead_speed_mps(motor));
        assert(p.result.valid && p.result.target_y==35); // 重新允许后仍平滑恢复外扩。
    }
    assert(settled(1.0,early_bend,image).result.target_y==40);
    assert(settled(7.0,early_bend,image).result.target_y==35); // 外扩上限。
    assert(settled(1.5,early_bend,image,40).result.target_y==40); // 不越ROI。
    auto medium=trace(0,25);
    for(auto* line:{&medium.left,&medium.right,&medium.center})
        for(auto& p:*line) p.x+=std::max(0,61-p.y)/2;
    assert(settled(0,medium,image).result.target_y==52);
    assert(settled(1.5,medium,image).result.target_y==48);
    assert(settled(1.5,trace(1,43),image).result.target_y==61);
    assert(settled(1.5,trace(-1,43),image).result.target_y==61);
    assert(settled(1.5,trace(0,55),image).result.target_y==61);
    for(double bad:{0.0,-1.0,7.01,std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::quiet_NaN()})
        assert(settled(bad,early_bend,image).result.target_y==43);
    for(int pixel:{kRoadBlack,kRoadInvalid}) {
        auto distant_block=image.clone(); distant_block.row(40).setTo(pixel);
        auto p=settled(1.5,early_bend,distant_block);
        assert(p.result.valid && p.result.target_y>40); // 不越黑区，退近后仍逐帧恢复。
        distant_block.row(65).setTo(pixel);
        assert(!settled(1.5,early_bend,distant_block).result.valid);
    }
    // 高速状态在缺速、倒序时间或>500ms断流后清除。
    for(int fault=0;fault<3;++fault) {
        AdaptiveLookahead a; CrossTracker ct; CrossStraightPath cp;
        for(unsigned i=1;i<=100;++i)
            a.select(image,start,early_bend,ct,cp,missing,missing,{},{},config,i,i*11,25,1.5);
        const auto p=a.select(image,start,early_bend,ct,cp,missing,missing,{},{},config,
            101,fault==1?1000:fault==2?1601:1111,25,fault==0?0:1.5);
        assert(p.result.target_y==43);
    }
    CrossTracker fast_jt,slow_jt; CrossStraightPath fast_jc,slow_jc;
    AdaptiveLookahead fast_ja,slow_ja;
    for(unsigned i=1;i<=50;++i) {
        const auto a=fast_ja.select(junction,seed,observed,fast_jt,fast_jc,{l,lp,lc,lt},{r,rp,rc,rt},
            {},{},config,i,1000+i*11,25,1.5);
        const auto b=slow_ja.select(junction,seed,observed,slow_jt,slow_jc,{l,lp,lc,lt},{r,rp,rc,rt},
            {},{},config,i,1000+i*11,25);
        assert(a.result.valid==b.result.valid && a.result.target_y==b.result.target_y &&
            a.result.source==b.result.source && fast_jc.reason==slow_jc.reason &&
            fast_jt.phase()==slow_jt.phase());
    }
    // 正式主路径确实接收速度；不是仅选择器单测能外扩。
    cv::Mat straight(120,160,CV_8UC1,cv::Scalar(0));
    straight.colRange(60,101).setTo(255);
    MainPathProcessor main_slow,main_fast; MainPathFrame ms,mf;
    for(unsigned i=1;i<=100;++i) {
        ms=main_slow.update(straight,config,{},{},i,i*11,25);
        mf=main_fast.update(straight,config,{},{},i,i*11,25,{},1.5);
    }
    assert(ms.ring.guidance.result.valid && mf.ring.guidance.result.valid);
    assert(ms.ring.guidance.result.target_y==43 && mf.ring.guidance.result.target_y==35);
    const auto empty=run(image,{});
    assert(!empty.result.valid && empty.result.frame==frame);
    start.valid=false;
    assert(!run(image,trace(0,25)).result.valid);
    config.bottom_skip=58;
    assert(!adaptive_lookahead_config(config)); // 起扫61不能覆盖原图43～61（裁切后18～36）完整范围。
    std::cout<<"PASS: legacy adaptive + measured-speed 35..61, early bend, shape, freshness, white/cross and main-path guards\n";
}
