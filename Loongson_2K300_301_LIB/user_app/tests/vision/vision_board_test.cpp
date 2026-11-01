#include "vision_board.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>

namespace {
using namespace vision;
const StartLine start{true,92,25,134};
cv::Mat scene(cv::Rect base={70,50,12,4}) {
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    image(cv::Rect(25,25,110,68)).setTo(255);
    if(base.area()) {
        const cv::Rect graphic{base.x+base.width/4,base.y-6,std::max(2,base.width/2),2};
        image(graphic).setTo(0);image(base).setTo(0);
    }
    return image;
}
BoardBypassTuning calibrated() {
    BoardBypassTuning t;t.avoid_m=.05;t.pass_m=.18;t.cooldown_m=.20;
    return t; // 仅测试输入，不是本车标定值。
}
BoardTrack measured(std::uint64_t id,cv::Rect box) {
    BoardTrack t;t.id=id;t.observed=t.confirmed=true;t.current.box=box;t.last_box=box;
    return t;
}
void detection_and_tracking() {
    for(int scale:{1,2}) {
        auto image=scene();if(scale==2)cv::resize(image,image,{320,240},0,0,cv::INTER_NEAREST);
        auto s=start;s.y*=scale;s.left_x*=scale;s.right_x=(s.right_x+1)*scale-1;
        const auto original=image.clone();
        auto bases=find_board_bases(image,s,25*scale);
        assert(bases.size()==1 && bases[0].box==cv::Rect(70*scale,50*scale,12*scale,4*scale));
        assert(cv::norm(original,image,cv::NORM_INF)==0);
    }
    assert(find_board_bases(scene({}),start,25).empty());
    auto no_graphic=scene({});no_graphic(cv::Rect(70,50,12,4)).setTo(0);
    assert(find_board_bases(no_graphic,start,25).empty()); // 孤立黑条不能当作目标板结构。
    assert(find_board_bases(scene({25,50,12,4}),start,25).empty()); // 与赛道外黑区连通。
    assert(find_board_bases(scene({70,25,12,4}),start,25).empty()); // 裁切到ROI顶。
    assert(find_board_bases(scene({70,89,12,4}),start,25).empty()); // 车头遮挡附近裁切。
    auto unknown=scene();unknown(cv::Rect(69,49,14,1)).setTo(125);
    assert(find_board_bases(unknown,start,25).empty());
    assert(find_board_bases(scene({70,50,4,4}),start,25).empty()); // 方形噪声。
    auto disconnected=scene();disconnected.row(65).setTo(0);
    assert(find_board_bases(disconnected,start,25).empty()); // 不在起扫点相通的白区。
    auto diagonal=scene({});cv::Point2f corners[4];cv::RotatedRect({80,50},{16,4},25).points(corners);
    std::vector<cv::Point> polygon;for(auto p:corners)polygon.push_back(p);
    cv::fillConvexPoly(diagonal,polygon,cv::Scalar(0));
    diagonal(cv::Rect(76,38,8,3)).setTo(0);
    assert(find_board_bases(diagonal,start,25).size()==1);
    auto sparse=diagonal.clone();sparse(cv::Rect(76,38,8,3)).setTo(255);
    sparse(cv::Rect(78,39,4,2)).setTo(0);
    assert(find_board_bases(sparse,start,25).empty()); // 太稀疏的黑点不提供充分板面证据。
    auto island=scene({});cv::ellipse(island,{95,45},{14,4},0,0,360,cv::Scalar(0),-1);
    assert(find_board_bases(island,start,25).empty()); // 细长黑岛不能只凭长宽比当底座。

    BoardBaseTracker tracker;
    auto track=tracker.update(scene(),start,1,1,25);assert(track.observed && !track.confirmed);
    track=tracker.update(scene({71,51,12,4}),start,2,41,25);const auto id=track.id;
    track=tracker.update(scene({72,52,12,4}),start,3,81,25);assert(track.confirmed && track.id==id);
    cv::Mat overlay;cv::cvtColor(scene(),overlay,cv::COLOR_GRAY2BGR);const auto clean=overlay.clone();
    draw_board_track(overlay,track,25);
    assert(cv::norm(overlay.rowRange(25,52),clean.rowRange(25,52),cv::NORM_INF)>0);
    auto pending=track;pending.confirmed=false;pending.current.box={70,65,12,4};
    auto waiting=clean.clone();draw_board_track(waiting,pending,25);
    assert(cv::norm(waiting(cv::Rect(70,65,12,4)),clean(cv::Rect(70,65,12,4)),cv::NORM_INF)==0);
    track=tracker.update(scene({}),start,4,121,25);
    assert(!track.observed && track.confirmed && track.id==id && track.current.box.empty());
    track=tracker.update(scene({110,52,12,4}),start,5,161,25);
    assert(!track.observed && track.id==id); // 不跳到远处假目标。
    track=tracker.update(scene({110,52,12,4}),start,6,241,25);assert(!track.id);
    track=tracker.update(scene({110,52,12,4}),start,7,281,25);assert(track.observed && track.id!=id);
    track=tracker.update(scene(),start,7,281,25);assert(!track.id && !track.observed);
    track=tracker.update(scene(),start,8,600,25);assert(!track.confirmed);
    track=tracker.update(scene(),start,9,640,25);assert(!track.confirmed);
    track=tracker.update(scene(),start,10,680,25);assert(track.confirmed);
    track=tracker.update({},start,11,720,25);assert(!track.id);

    BoardBaseTracker ambiguous;auto two=scene();two(cv::Rect(100,50,12,4)).setTo(0);
    two(cv::Rect(103,44,6,2)).setTo(0);
    assert(!ambiguous.update(two,start,1,1,25).id);
    // 不连续看到三次不能确认。
    BoardBaseTracker interrupted;
    interrupted.update(scene(),start,1,1,25);
    interrupted.update(scene({}),start,2,41,25);
    assert(!interrupted.update(scene(),start,3,81,25).confirmed);
}
void bypass_both_directions() {
    for(auto dir:{BoardDirection::Left,BoardDirection::Right}) {
        for(int scale:{1,2}) {
            BoardBypassMachine machine;BoardMotion motion;motion.enabled=true;motion.direction=dir;
            motion.forward_m=0;motion.side_path_valid=true;
            auto tuning=calibrated();const cv::Size size(160*scale,120*scale);
            auto track=measured(7,{70*scale,62*scale,12*scale,4*scale});
            auto status=machine.update(track,motion,size,1,tuning);
            assert(status.phase==BoardPhase::Avoid && status.direction==dir);
            assert(status.action==(dir==BoardDirection::Left?BoardAction::KeepLeft:BoardAction::KeepRight));
            // 只是前进、目标仍在中央，不构成侧向通过。
            motion.forward_m=.08;status=machine.update(track,motion,size,41,tuning);
            assert(status.phase==BoardPhase::Avoid);
            track.current.box={dir==BoardDirection::Left?92*scale:56*scale,81*scale,12*scale,4*scale};
            status=machine.update(track,motion,size,81,tuning);assert(status.phase==BoardPhase::Pass);
            track.observed=false;track.current={};
            motion.forward_m=.10;status=machine.update(track,motion,size,121,tuning);
            assert(status.phase==BoardPhase::Pass); // 漏检不等于完成通过。
            motion.forward_m=.28;status=machine.update(track,motion,size,161,tuning);
            assert(status.phase==BoardPhase::Recover && status.action==BoardAction::ReturnToLane);
            auto reappeared=machine;auto current=track;current.observed=true;
            current.current.box={70*scale,62*scale,12*scale,4*scale};
            assert(reappeared.update(current,motion,size,201,tuning).phase==BoardPhase::Fault);
            motion.normal_path_valid=true;machine.update(track,motion,size,201,tuning);
            motion.normal_path_valid=false;machine.update(track,motion,size,281,tuning);
            motion.normal_path_valid=true;machine.update(track,motion,size,321,tuning);
            status=machine.update(track,motion,size,441,tuning);assert(status.phase==BoardPhase::Recover);
            status=machine.update(track,motion,size,481,tuning);assert(status.phase==BoardPhase::Cooldown);
            motion.forward_m=.50;
            status=machine.update(track,motion,size,521,tuning);assert(status.phase==BoardPhase::Cooldown);
            track={};status=machine.update(track,motion,size,561,tuning);assert(status.phase==BoardPhase::Search);
        }
    }
}
void protections() {
    auto track=measured(1,{70,62,12,4});BoardMotion motion;BoardBypassMachine observer;
    auto status=observer.update(track,motion,{160,120},1);
    assert(status.phase==BoardPhase::Approach && status.action==BoardAction::Observe);
    motion.enabled=true;motion.direction=BoardDirection::Left;motion.forward_m=0;motion.side_path_valid=true;
    BoardBypassMachine uncalibrated;status=uncalibrated.update(track,motion,{160,120},1);
    assert(status.phase==BoardPhase::Fault && status.action==BoardAction::Stop);
    auto tuning=calibrated();BoardBypassMachine straight;
    motion.direction=BoardDirection::Straight;
    status=straight.update(track,motion,{160,120},1,tuning);assert(status.phase==BoardPhase::Approach);
    motion.direction=BoardDirection::Unknown;BoardBypassMachine unknown;
    assert(unknown.update(track,motion,{160,120},1,tuning).phase==BoardPhase::Approach);
    motion.direction=BoardDirection::Left;
    for(int failure=0;failure<9;++failure) {
        BoardBypassMachine machine;auto m=motion;auto t=track;
        assert(machine.update(t,m,{160,120},1,tuning).phase==BoardPhase::Avoid);
        std::uint64_t now=41;
        switch(failure) {
        case 0:m.enabled=false;break;
        case 1:m.side_path_valid=false;break;
        case 2:m.forward_m=-1;break;
        case 3:t.id=2;break;
        case 4:m.direction=BoardDirection::Right;break;
        case 5:t.observed=false;t.current={};break;
        case 6:now=500;break;
        case 7:now=1;break;
        case 8:t.current={};break;
        }
        status=machine.update(t,m,{160,120},now,tuning);
        assert(status.phase==BoardPhase::Fault && status.action==BoardAction::Stop);
        assert(machine.update(track,motion,{160,120},now+1,tuning).phase==BoardPhase::Fault);
    }
    BoardBypassMachine stationary;stationary.update(track,motion,{160,120},1,tuning);
    for(std::uint64_t now=101;now<=4101;now+=100)status=stationary.update(track,motion,{160,120},now,tuning);
    assert(status.phase==BoardPhase::Fault); // 停着看目标不能靠时间完成绕行。
}
void image_sequence() {
    for(auto direction:{BoardDirection::Left,BoardDirection::Right}) {
        BoardBaseTracker tracker;BoardBypassMachine machine;BoardMotion motion;
        motion.enabled=true;motion.direction=direction;motion.side_path_valid=true;
        auto tuning=calibrated();bool avoided=false,passed=false,recovered=false,cooled=false;
        BoardBypassStatus status;
        for(unsigned n=1;n<=36;++n) {
            cv::Rect box;
            if(n<=3)box={70,50,12,4};
            else if(n<=13) {
                const int step=static_cast<int>(n)-3;
                box={70+(direction==BoardDirection::Left?2:-2)*step,50+3*step,12,4};
            }
            motion.forward_m=n<=13?n*.01:.13+(n-13)*.04;
            motion.normal_path_valid=n>13;
            const auto track=tracker.update(scene(box),start,n,1+(n-1)*40,25);
            status=machine.update(track,motion,{160,120},1+(n-1)*40,tuning);
            assert(status.phase!=BoardPhase::Fault);
            avoided|=status.phase==BoardPhase::Avoid;passed|=status.phase==BoardPhase::Pass;
            recovered|=status.phase==BoardPhase::Recover;cooled|=status.phase==BoardPhase::Cooldown;
        }
        assert(avoided && passed && recovered && cooled && status.phase==BoardPhase::Search);
    }
}
}
int main() {
    detection_and_tracking();bypass_both_directions();protections();image_sequence();
    std::cout<<"PASS board base detection, tracking, mirrored bypass phases, loss/odometry/direction/timeout gates\n";
}
