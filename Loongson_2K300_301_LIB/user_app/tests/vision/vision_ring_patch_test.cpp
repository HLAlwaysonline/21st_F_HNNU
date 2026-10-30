#include "vision_ring_patch.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    using namespace vision;
    static_assert(static_cast<unsigned>(RingPatchStage::FirstSeen)==2,"AP is stage 2");
    static_assert(static_cast<unsigned>(RingPatchStage::InitialEntry)==3,"entry V is stage 3");
    const StartLine start{true,92,30,130},right_start{true,92,29,129};
    RingPatchFeatures f;f.a={35,80};f.p={60,40};f.entry_v={70,45};
    f.inner_v={70,65};f.outer_v={110,55};
    const auto mirrored=[](cv::Point p) {return cv::Point(159-p.x,p.y);};
    RingPatchFeatures mirror;
    mirror.a=mirrored(f.a);mirror.p=mirrored(f.p);mirror.entry_v=mirrored(f.entry_v);
    mirror.inner_v=mirrored(f.inner_v);mirror.outer_v=mirrored(f.outer_v);
    RingPatchMachine l,r;
    assert(!l.start(RingSide::None) && !l.start(static_cast<RingSide>(99)));
    assert(!l.advance(RingPatchStage::Discover));
    assert(l.start(RingSide::Left) && r.start(RingSide::Right));
    assert(l.status().stage==RingPatchStage::Discover && !l.start(RingSide::Right));
    assert(!l.advance(RingPatchStage::InitialEntry));
    assert(!l.advance(RingPatchStage::Normal));
    const cv::Point2f near[]={{-1,-1},{35,80},{144.5f,92},{-1,-1},{70,65},{30,92}};
    const cv::Point2f far[]={{-1,-1},{60,40},{70,45},{-1,-1},{0,58},{110,55}};
    for(unsigned step=1;step<=6;++step) {
        const auto lp=make_ring_patch(l.status(),f,start,{160,120},25);
        const auto rp=make_ring_patch(r.status(),mirror,right_start,{160,120},25);
        if(step==1 || step==4) {
            assert(lp.reason==RingPatchReason::NoPatch && rp.reason==lp.reason);
            assert(lp.points.empty() && rp.points.empty());
        } else {
            assert(lp.reason==RingPatchReason::Ready && rp.reason==lp.reason);
            assert(lp.points.front()==near[step-1] && lp.points.back()==far[step-1]);
            assert(lp.points.size()<=68 && lp.points.size()==rp.points.size());
            assert(lp.boundary!=RingSide::None && rp.boundary!=RingSide::None && rp.boundary!=lp.boundary);
            if(step==2)assert(lp.boundary==RingSide::Left);
            if(step==3)assert(lp.boundary==RingSide::Right);
            for(std::size_t i=0;i<lp.points.size();++i) {
                assert(std::abs(lp.points[i].x+rp.points[i].x-159)<.001f);
                assert(lp.points[i].y==rp.points[i].y && lp.points[i].y>=25 && lp.points[i].y<=92);
                if(i)assert(lp.points[i-1].y==lp.points[i].y+1);
            }
        }
        const auto next=step==6?RingPatchStage::Normal:static_cast<RingPatchStage>(step+1);
        assert(l.advance(next) && r.advance(next));
    }
    assert(l.status().side==RingSide::None && r.status().side==RingSide::None);
    assert(make_ring_patch(l.status(),{},start,{160,120},25).reason==RingPatchReason::NoPatch);
    assert(l.start(RingSide::Right) && l.advance(RingPatchStage::FirstSeen));
    assert(make_ring_patch(l.status(),{},start,{160,120},25).reason==RingPatchReason::MissingFeature);
    const auto stage=[](RingPatchStage s) {return RingPatchStatus{s,RingSide::Left};};
    for(cv::Point invalid:{cv::Point(50,24),cv::Point(50,93),cv::Point(160,50)}) {
        auto bad=f;bad.p=invalid;
        assert(make_ring_patch(stage(RingPatchStage::FirstSeen),bad,start,{160,120},25).reason==RingPatchReason::MissingFeature);
        assert(make_ring_patch(stage(RingPatchStage::Leaving),bad,start,{160,120},25).reason==RingPatchReason::Ready);
        bad.outer_v=invalid;
        assert(make_ring_patch(stage(RingPatchStage::Leaving),bad,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    }
    auto missing=f;missing.entry_v={-1,-1}; // P或IV不能替代入环V。
    assert(make_ring_patch(stage(RingPatchStage::InitialEntry),missing,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    missing=f;missing.inner_v={-1,-1};
    assert(make_ring_patch(stage(RingPatchStage::InnerExit),missing,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    missing=f;missing.outer_v={-1,-1};
    assert(make_ring_patch(stage(RingPatchStage::Leaving),missing,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    auto held=f;held.p_held=true;
    assert(make_ring_patch(stage(RingPatchStage::Leaving),held,start,{160,120},25).points==
        make_ring_patch(stage(RingPatchStage::Leaving),f,start,{160,120},25).points);
    for(const auto s:{RingPatchStage::FirstSeen,RingPatchStage::InitialEntry,RingPatchStage::InnerExit,RingPatchStage::Leaving}) {
        auto horizontal=f;
        if(s==RingPatchStage::FirstSeen)horizontal.p.y=horizontal.a.y;
        if(s==RingPatchStage::InitialEntry)horizontal.entry_v.y=start.y;
        if(s==RingPatchStage::InnerExit)horizontal.inner_v.y=58;
        if(s==RingPatchStage::Leaving)horizontal.outer_v.y=start.y;
        const auto line=make_ring_patch(stage(s),horizontal,start,{160,120},25);
        assert(line.reason==RingPatchReason::Ready && line.points.size()>1);
        for(const auto p:line.points)assert(p.y==line.points.front().y);
    }
    assert(make_ring_patch({RingPatchStage::FirstSeen,RingSide::None},f,start,{160,120},25).points.empty());
    assert(make_ring_patch({static_cast<RingPatchStage>(7),RingSide::Left},f,start,{160,120},25).points.empty());
    assert(make_ring_patch(stage(RingPatchStage::FirstSeen),f,{}, {160,120},25).points.empty());
    assert(make_ring_patch(stage(RingPatchStage::FirstSeen),f,start,{160,120},92).points.empty());
    std::cout<<"PASS: six sequential stages, AP/entry-V/inner-V/left-seed/exit-V geometry, mirror, half-pixel midpoint and finite horizontal patches\n";
}
