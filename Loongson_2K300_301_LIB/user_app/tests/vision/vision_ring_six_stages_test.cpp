#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
using namespace vision;
unsigned checked_frame=0;
unsigned stage_number(RingPatchStage stage) { return static_cast<unsigned>(stage); }
RingPatchFrame feed(RingPatchMachine& machine,const cv::Mat& image,std::uint64_t time) {
    const auto saved=image.clone();
    const auto start=find_start_line(image,27,6);
    BorderTrace left,right;trace_borders(image,start,left,right,25);
    const auto f=machine.update(image,start,left,right,time,25);
    assert(cv::norm(image,saved,cv::NORM_INF)==0);
    return f;
}
void enter_leaving(RingPatchMachine& machine) {
    assert(machine.start(RingSide::Left));
    for(unsigned n=2;n<=6;++n)assert(machine.advance(static_cast<RingPatchStage>(n)));
}
void white_pixel(const cv::Mat& image,cv::Point pixel,bool neighbours=false) {
    assert(pixel.x>0 && pixel.x<image.cols-1 && pixel.y>=25 && pixel.y<=92);
    for(int dx=neighbours?-1:0;dx<=(neighbours?1:0);++dx) {
        const auto p=pixel+cv::Point(dx,0);
        if(road_pixel_at(image,p.x,p.y)!=kRoadWhite)
            std::cerr<<"F"<<checked_frame<<" center/connection nonwhite "<<p<<" parent="<<pixel<<" dx="<<dx<<'\n';
        assert(road_pixel_at(image,p.x,p.y)==kRoadWhite);
        assert(!vehicle_occluded(p.x,p.y,image.size()));
    }
}
void check_guidance(const cv::Mat& image,const GuidancePath& path,RingPatchStage stage,
    unsigned frame,std::uint64_t time) {
    checked_frame=frame;
    assert(path.path_source!=PathSource::TrendPrediction);
    for(std::size_t i=0;i<path.center.size();++i) {
        const auto point=path.center[i];
        assert(std::isfinite(point.x) && std::isfinite(point.y));
        const cv::Point p(cvRound(point.x),cvRound(point.y));
        // vision_guidance.cpp封口相遇规则：末点可窄于3像素，固定前瞻仍必须三白。
        // 仅阶段4正常扫线的EdgeMeeting最后一点沿用这一既有例外。
        const bool meeting_tip=stage==RingPatchStage::Inside && path.path_source==PathSource::EdgeMeeting &&
            i+1==path.center.size() && p.y!=path.result.target_y;
        if(!meeting_tip && (road_pixel_at(image,p.x-1,p.y)!=kRoadWhite || road_pixel_at(image,p.x+1,p.y)!=kRoadWhite))
            std::cerr<<"F"<<frame<<" center index="<<i<<" floating="<<point
                <<" valid="<<path.result.valid<<" source="<<int(path.path_source)<<'\n';
        white_pixel(image,p,!meeting_tip);
        if(i) {
            const cv::Point previous(cvRound(path.center[i-1].x),cvRound(path.center[i-1].y));
            cv::LineIterator line(image,previous,p,8);
            for(int j=0;j<line.count;++j,++line)white_pixel(image,line.pos());
        }
    }
    if(!path.result.valid)return;
    const auto& target=path.result;
    assert(target.frame==frame && target.timestamp_ms==time);
    assert(target.target_found && target.target_y==55 && target.source!=PathSource::None);
    const double tx=target.center_x2*.5;
    white_pixel(image,{cvRound(tx),55},true);
    bool on_current_center=false;
    for(std::size_t i=0;i<path.center.size();++i) {
        const auto p=path.center[i];
        if(std::abs(p.y-55)<1e-4 && std::abs(p.x-tx)<=.501)on_current_center=true;
        if(!i)continue;
        const auto previous=path.center[i-1];
        if((previous.y-55)*(p.y-55)>0 || std::abs(p.y-previous.y)<1e-5)continue;
        const double x=previous.x+(p.x-previous.x)*(55-previous.y)/(p.y-previous.y);
        if(std::abs(x-tx)<=.501)on_current_center=true;
    }
    assert(on_current_center);
}
void finite_patch(const RingPatch& patch,cv::Point2f a,cv::Point2f b) {
    assert(patch.reason==RingPatchReason::Ready && !patch.points.empty());
    const auto near=patch.points.front(),far=patch.points.back();
    assert((cv::norm(near-a)<1e-3 && cv::norm(far-b)<1e-3) ||
        (cv::norm(near-b)<1e-3 && cv::norm(far-a)<1e-3));
    for(std::size_t i=0;i<patch.points.size();++i) {
        const auto p=patch.points[i];
        assert(std::isfinite(p.x) && std::isfinite(p.y));
        assert(p.x>=0 && p.x<160 && p.y>=25 && p.y<=92);
        if(i)assert(p.y<=patch.points[i-1].y);
    }
}
cv::Mat straight() {
    cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
    image(cv::Rect(20,25,129,68)).setTo(255);
    return image;
}
cv::Mat outlet(int v_y) {
    auto image=straight();
    // 当前右边界凹V；凸P属于连着左画框的黑支路，允许先于V离场。
    std::vector<cv::Point> notch{{110,v_y},{159,v_y-20},{159,v_y+20}};
    cv::fillConvexPoly(image,notch,cv::Scalar(0));
    cv::ellipse(image,{0,60},{60,12},0,0,360,cv::Scalar(0),cv::FILLED);
    image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
    return image;
}
void leaving_guards(const cv::Mat& real390,const cv::Mat& real410) {
    RingPatchMachine machine;enter_leaving(machine);
    // 尚未观察到本阶段外V时，即使长期没有角点也不能结束。
    for(unsigned time:{1u,81u,161u}) {
        const auto f=feed(machine,straight(),time);
        assert(f.status.stage==RingPatchStage::Leaving && f.features.outer_v.x<0);
    }
    auto actual=feed(machine,real390,200);
    assert(actual.status.stage==RingPatchStage::Leaving && actual.reason==RingFrameReason::Ready);
    assert(actual.features.outer_v.x>=0 && actual.features.p.x>=0 && !actual.features.p_held);
    const auto last_p=actual.features.p;
    auto no_p=real390.clone();
    // 保留上方凹V的两臂，只移除它下方左侧的凸P；不复用旧轮廓。
    cv::rectangle(no_p,{0,actual.features.outer_v.y+6},{80,80},cv::Scalar(255),cv::FILLED);
    auto held=feed(machine,no_p,232);
    assert(held.status.stage==RingPatchStage::Leaving && held.features.outer_v.x>=0);
    assert(held.features.p_held && held.features.p==last_p);
    finite_patch(held.patch,held.features.p,held.features.outer_v);
    const auto missing=feed(machine,straight(),264);
    assert(missing.status.stage==RingPatchStage::Leaving && missing.features.outer_v.x<0);
    assert(missing.patch.points.empty()); // 外V漏检时不画旧V。
    actual=feed(machine,real410,296);
    assert(actual.status.stage==RingPatchStage::Leaving && actual.features.outer_v.x>=0);
    assert(actual.features.p.x>=0 && !actual.features.p_held);
    auto unknown=real410.clone();unknown(cv::Rect(0,25,160,68)).setTo(kRoadInvalid);
    for(unsigned time:{328u,408u,488u}) {
        const auto f=feed(machine,unknown,time);
        assert(f.status.stage==RingPatchStage::Leaving && f.patch.points.empty());
        assert(f.reason==RingFrameReason::BadInput);
    }
    assert(feed(machine,real410,520).features.outer_v.x>=0);
    // 长断流后不能把旧的可见/移动证据接到新一轮缺失上。
    for(unsigned time:{1200u,1280u,1360u})
        assert(feed(machine,straight(),time).status.stage==RingPatchStage::Leaving);

    RingPatchMachine exit;enter_leaving(exit);
    std::uint64_t time=1;
    for(int y=45;y<=85;y+=8,time+=32) {
        const auto f=feed(exit,outlet(y),time);
        if(f.features.outer_v.x<0)
            std::cerr<<"synthetic outer V missing y="<<y<<" reason="<<int(f.reason)<<'\n';
        assert(f.status.stage==RingPatchStage::Leaving && f.features.outer_v.x>=0);
    }
    // 已具备边缘离场证据时，短暂漏检后恢复必须重新计时。
    auto short_loss=exit;
    assert(feed(short_loss,straight(),time).status.stage==RingPatchStage::Leaving);
    assert(feed(short_loss,outlet(85),time+32).features.outer_v.x>=0);
    const auto first_missing=time+64;
    for(const auto t:{first_missing,first_missing+40,first_missing+79}) {
        const auto f=feed(short_loss,straight(),t);
        assert(f.status.stage==RingPatchStage::Leaving && f.features.outer_v.x<0 && f.patch.points.empty());
    }
    const auto ended=feed(short_loss,straight(),first_missing+80);
    assert(ended.status.stage==RingPatchStage::Normal && ended.status.side==RingSide::None);
    assert(ended.patch.points.empty());

    auto with_unknown=exit;
    assert(feed(with_unknown,straight(),time).status.stage==RingPatchStage::Leaving);
    for(const auto t:{time+40,time+120}) {
        const auto f=feed(with_unknown,unknown,t);
        assert(f.status.stage==RingPatchStage::Leaving && f.reason==RingFrameReason::BadInput);
    }
    // Unknown中断已开始的离场确认，随后仍须重新累积完整80ms。
    const auto known_missing=time+152;
    assert(feed(with_unknown,straight(),known_missing).status.stage==RingPatchStage::Leaving);
    assert(feed(with_unknown,straight(),known_missing+79).status.stage==RingPatchStage::Leaving);
    assert(feed(with_unknown,straight(),known_missing+80).status.stage==RingPatchStage::Normal);

    auto with_gap=exit;
    for(const auto t:{time+600,time+680,time+760}) {
        const auto f=feed(with_gap,straight(),t);
        assert(f.status.stage==RingPatchStage::Leaving && f.features.p.x<0 && !f.features.p_held);
    }
}
}

int main(int argc,char** argv) {
    using namespace vision;
    assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    std::vector<cv::Mat> images;
    for(;;) {
        cv::Mat image(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(image.data),19200);if(!input)break;
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        images.push_back(image);
    }
    assert(images.size()==456);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    leaving_guards(images[389],images[409]);
    std::cout<<"PASS directed exit P freeze/current V/short loss/Unknown/gap guards\n"<<std::flush;
    RingDebugProcessor processor;
    std::array<unsigned,7> first{},count{},patch_count{},valid{};
    unsigned previous=0;
    std::uint64_t inner_missing_since=0;
    for(unsigned n=1;n<=images.size();++n) {
        const auto& image=images[n-1];const auto saved=image.clone();
        const auto time=1+static_cast<std::uint64_t>(std::llround((n-1)*1000./30));
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,time,25);
        const auto& ring=f.result.ring;const auto stage=stage_number(ring.status.stage);
        assert(stage<=6 && stage>=previous && stage<=previous+1);
        if(stage!=previous) {
            if(stage==6)assert(inner_missing_since && time-inner_missing_since>=80);
            first[stage]=n;previous=stage;
        }
        ++count[stage];
        if(stage)assert(ring.status.side==RingSide::Left);
        if(ring.patch.reason==RingPatchReason::Ready)++patch_count[stage];
        if(f.result.guidance.result.valid)++valid[stage];
        if(stage>=1)check_guidance(image,f.result.guidance,ring.status.stage,n,time);
        if(stage==1 || stage==4)assert(ring.patch.points.empty());
        if(stage==4)assert(ring.reason==RingFrameReason::Ordinary);
        if(stage==2 && ring.reason==RingFrameReason::Ready)
            finite_patch(ring.patch,ring.features.a,ring.features.p);
        if(stage==3) {
            if(n<=159) {
                assert(ring.features.entry_v.x>=0 && ring.reason==RingFrameReason::Ready);
                finite_patch(ring.patch,{(f.start.right_x+159)*.5f,92},ring.features.entry_v);
                assert(!ring.outer_trace.points.empty() && ring.outer_trace.points.front()==ring.features.entry_v);
                bool moved_left=false;
                for(std::size_t i=0;i<ring.outer_trace.points.size();++i) {
                    const auto p=ring.outer_trace.points[i];
                    assert(road_pixel_at(image,p.x,p.y)==kRoadWhite && !vehicle_occluded(p.x,p.y,image.size()));
                    if(i)assert(std::max(std::abs(p.x-ring.outer_trace.points[i-1].x),
                        std::abs(p.y-ring.outer_trace.points[i-1].y))==1);
                    if(i<=4 && p.x<ring.features.entry_v.x)moved_left=true;
                }
                assert(moved_left);
            } else assert(ring.features.entry_v.x<0 && ring.patch.points.empty());
        }
        if(n==122)assert(stage==3 && ring.features.entry_v==cv::Point(77,45));
        if(stage==5 && n<=333) {
            assert(ring.features.inner_v.x>=0 && ring.reason==RingFrameReason::Ready);
            finite_patch(ring.patch,ring.features.inner_v,{0,30});
        }
        if(n==333)assert(stage==5 && cv::norm(ring.features.inner_v-cv::Point(106,85))<=2);
        if(stage==5 && n>=334) {
            assert(ring.features.inner_v.x<0 && ring.patch.points.empty());
            if(!inner_missing_since)inner_missing_since=time;
        }
        if(n>=370) {
            assert(stage==6 && ring.features.outer_v.x>=0 && ring.features.p.x>=0);
            assert(!ring.features.p_held && ring.reason==RingFrameReason::Ready);
            finite_patch(ring.patch,ring.features.p,ring.features.outer_v);
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
    }
    assert(previous==6 && first[1]>0 && first[2]>first[1]);
    assert(first[3]>=121 && first[3]<=122 && patch_count[3]==39);
    assert(first[4]>=163 && first[4]<=166 && count[4]>50);
    assert(first[5]>=233 && first[5]<=237);
    assert(first[6]>=337 && first[6]<=339);
    for(unsigned stage=1;stage<=6;++stage)assert(count[stage]>0);
    std::cout<<"PASS six stages; complete 456 raw frames; no invented final exit; current pixels/targets immutable\n";
    std::cout<<"stage,first,frames,patches,valid55\n";
    for(unsigned stage=0;stage<=6;++stage)
        std::cout<<stage<<','<<first[stage]<<','<<count[stage]<<','<<patch_count[stage]<<','<<valid[stage]<<'\n';
}
