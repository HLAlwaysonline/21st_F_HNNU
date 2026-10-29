#include "vision_ring_patch.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    using namespace vision;
    const StartLine start{true,92,30,130};
    RingPatchFeatures f;
    f.a={35,80}; f.p={60,40}; f.inner_v={70,45}; f.outer_v={110,55};
    f.inner_break={45,50}; f.outer_break={115,60};
    f.exit_anchor={0,45};
    const auto mirrored = [](cv::Point p) { return cv::Point(159-p.x,p.y); };
    RingPatchFeatures mirror;
    mirror.a=mirrored(f.a); mirror.p=mirrored(f.p);
    mirror.inner_v=mirrored(f.inner_v); mirror.outer_v=mirrored(f.outer_v);
    mirror.inner_break=mirrored(f.inner_break); mirror.outer_break=mirrored(f.outer_break);
    mirror.exit_anchor=mirrored(f.exit_anchor);
    const StartLine right_start{true,92,29,129};
    RingPatchMachine l, r;
    assert(!l.start(RingSide::None) && !l.start(static_cast<RingSide>(99)));
    assert(!l.advance(RingPatchStage::FirstSeen));
    assert(l.start(RingSide::Left) && r.start(RingSide::Right));
    assert(!l.start(RingSide::Right));
    assert(!l.advance(RingPatchStage::FirstExit)); // 不准1→3跳步。
    assert(!l.advance(RingPatchStage::Normal)); // 不准活动中直接当作绕环完成。
    const cv::Point2f near[]={{35,80},{144.5f,92},{130,92},{130,92},{115,60},{110,55},{130,92}};
    const cv::Point far[]={{60,40},{70,45},{70,45},{110,55},{0,25},{0,45},{110,55}};
    for (unsigned step=1; step<=7; ++step)
    {
        const auto lp=make_ring_patch(l.status(),f,start,{160,120},25);
        const auto rp=make_ring_patch(r.status(),mirror,right_start,{160,120},25);
        {
            assert(lp.reason==RingPatchReason::Ready && rp.reason==lp.reason);
            assert(lp.points.front()==cv::Point2f(near[step-1]));
            assert(lp.points.back()==cv::Point2f(far[step-1]));
            assert(lp.points.size()<=68 && lp.points.size()==rp.points.size());
            assert(lp.boundary==(step==1?RingSide::Left:RingSide::Right));
            assert(rp.boundary!=lp.boundary && rp.boundary!=RingSide::None);
            for(std::size_t i=0;i<lp.points.size();++i)
            {
                assert(std::abs(lp.points[i].x+rp.points[i].x-159)<0.001f);
                assert(lp.points[i].y==rp.points[i].y && lp.points[i].y>=25 && lp.points[i].y<=92);
                if(i) assert(lp.points[i-1].y==lp.points[i].y+1);
            }
        }
        const auto next=step==7?RingPatchStage::Normal:static_cast<RingPatchStage>(step+1);
        assert(l.advance(next) && r.advance(next));
    }
    assert(l.status().side==RingSide::None && r.status().side==RingSide::None);
    assert(make_ring_patch(l.status(),{},start,{160,120},25).reason==RingPatchReason::NoPatch);
    assert(l.start(RingSide::Right)); // 完整出环后才允许重新选侧。
    const auto missing=make_ring_patch(l.status(),{},start,{160,120},25);
    assert(missing.reason==RingPatchReason::MissingFeature && missing.points.empty());
    const RingPatchStatus inside{RingPatchStage::Inside,RingSide::Left};
    assert(make_ring_patch(inside,{},start,{160,120},25).reason==RingPatchReason::NoPatch);
    assert(make_ring_patch({RingPatchStage::ExitApproach,RingSide::Left},{},start,{160,120},25).reason==RingPatchReason::NoPatch);
    auto no_anchor=f;no_anchor.exit_anchor={-1,-1};
    assert(make_ring_patch({RingPatchStage::ExitApproach,RingSide::Left},no_anchor,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    for(cv::Point invalid : {cv::Point(50,24),cv::Point(50,93),cv::Point(160,50)})
    {
        auto bad=f; bad.p=invalid;
        assert(make_ring_patch(l.status(),bad,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    }
    auto horizontal=f; horizontal.p.y=horizontal.a.y;
    assert(make_ring_patch(l.status(),horizontal,start,{160,120},25).reason==RingPatchReason::Ready);
    assert(make_ring_patch({RingPatchStage::InitialEntry,RingSide::Left},
        horizontal,StartLine{true,45,30,130},{160,120},25).reason!=RingPatchReason::Ready);
    assert(make_ring_patch({RingPatchStage::FirstSeen,RingSide::None},f,start,{160,120},25).points.empty());
    assert(make_ring_patch({static_cast<RingPatchStage>(99),RingSide::Left},f,start,{160,120},25).points.empty());
    assert(make_ring_patch(l.status(),f,{}, {160,120},25).points.empty());
    assert(make_ring_patch(l.status(),f,start,{160,120},92).points.empty());
    auto no_v=f; no_v.inner_v={-1,-1}; // 即使有P，第二阶段也不能退回连接P。
    assert(make_ring_patch({RingPatchStage::InitialEntry,RingSide::Left},no_v,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    auto no_outer=f;no_outer.outer_v=no_outer.outer_break={-1,-1};
    assert(make_ring_patch({RingPatchStage::Leaving,RingSide::Left},no_outer,start,{160,120},25).reason==RingPatchReason::MissingFeature);
    // 几何补线没有二值图输入，更没有控制valid字段；不能把Ready冒充可行驶中线。
    std::cout<<"PASS: stages 0..7, requested outer-side entry, locked side, sequential confirmation and mirrored patches\n";
}
