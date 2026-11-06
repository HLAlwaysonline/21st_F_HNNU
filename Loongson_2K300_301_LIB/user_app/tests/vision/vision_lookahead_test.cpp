#include "vision_lookahead.hpp"
#include "vision_main_path.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>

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
    // 原图43行以远的弯道不再触发前瞻外扩，目标下限保持43。
    auto early_bend=trace(0,25);
    for(auto* line:{&early_bend.left,&early_bend.right,&early_bend.center})
        for(auto& p:*line) if(p.y<43) p.x+=(43-p.y)/2;
    for(int i=0;i<100;++i) {
        const auto p=run(image,early_bend);
        assert(p.result.valid && p.result.target_y==std::max(43,60-i) && p.result.deviation_x2==0);
    }
    auto medium=trace(0,25);
    for(auto* line:{&medium.left,&medium.right,&medium.center})
        for(auto& p:*line) p.x+=std::max(0,61-p.y)/2;
    assert(run(image,medium).result.target_y==52); // 保留按道路形状拉近前瞻。
    // 正式主路径同样使用43～61行的形状前瞻。
    cv::Mat straight(120,160,CV_8UC1,cv::Scalar(0));
    straight.colRange(60,101).setTo(255);
    MainPathProcessor main; MainPathFrame output;
    for(unsigned i=1;i<=100;++i) {
        output=main.update(straight,config,{},{},i,i*11,25);
        assert(output.ring.guidance.result.target_y>=43 && output.ring.guidance.result.target_y<=61);
    }
    assert(output.ring.guidance.result.valid && output.ring.guidance.result.target_y==43);
    const auto empty=run(image,{});
    assert(!empty.result.valid && empty.result.frame==frame);
    start.valid=false;
    assert(!run(image,trace(0,25)).result.valid);
    config.bottom_skip=58;
    assert(!adaptive_lookahead_config(config)); // 起扫61不能覆盖原图43～61（裁切后18～36）完整范围。
    std::cout<<"PASS: shape-only adaptive 43..61, straight/bend, white/cross and main-path guards\n";
}
