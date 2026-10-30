#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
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
    unsigned frame,std::uint64_t time,bool reacquired) {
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
    assert(target.target_found && target.source!=PathSource::None);
    const double tx=target.center_x2*.5;
    if(stage==RingPatchStage::FirstSeen || stage==RingPatchStage::InitialEntry ||
        stage==RingPatchStage::InnerExit || stage==RingPatchStage::Leaving) {
        int target_y=81;
        cv::Point2f expected(-1,-1);
        for(auto p:path.center)if(cvRound(p.y)>=55 && cvRound(p.y)<target_y) {
            target_y=cvRound(p.y);expected=p;
        }
        assert(target_y<=80 && target.source==((reacquired || stage==RingPatchStage::FirstSeen)?
            PathSource::RightNormal:PathSource::LeftNormal));
        assert(target.target_y==target_y && target.center_x2==cvRound(2*expected.x));
        white_pixel(image,{cvRound(tx),target.target_y},true);
        return;
    }
    assert(target.target_y==55);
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
    // 与入口相同的左连黑支路下尖端，不再使用右边界凹V或P。
    const std::vector<cv::Point> branch{{0,v_y-28},{68,v_y-6},{70,v_y},{67,v_y},{0,v_y-18}};
    cv::fillConvexPoly(image,branch,cv::Scalar(0));
    image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
    return image;
}
void leaving_guards(const cv::Mat& real390) {
    RingPatchMachine machine;enter_leaving(machine);
    // 尚未观察到本阶段外V时，即使长期没有角点也不能结束。
    for(unsigned time:{1u,81u,161u}) {
        const auto f=feed(machine,straight(),time);
        assert(f.status.stage==RingPatchStage::Leaving && f.features.outer_v.x<0);
    }
    auto actual=feed(machine,real390,200);
    assert(actual.status.stage==RingPatchStage::Leaving && actual.reason==RingFrameReason::Ready);
    assert(actual.features.outer_v==cv::Point(59,50) && actual.features.p.x<0 && !actual.features.p_held);
    finite_patch(actual.patch,{16,92},actual.features.outer_v);
    const auto missing=feed(machine,straight(),232);
    assert(missing.status.stage==RingPatchStage::Leaving && missing.features.outer_v.x<0);
    assert(missing.patch.points.empty()); // 漏检时不画旧V，未到边缘不能结束。
    actual=feed(machine,real390,264);
    assert(actual.status.stage==RingPatchStage::Leaving && actual.features.outer_v==cv::Point(59,50));
    assert(actual.features.p.x<0 && !actual.features.p_held);
    auto unknown=real390.clone();unknown(cv::Rect(0,25,160,68)).setTo(kRoadInvalid);
    for(unsigned time:{328u,408u,488u}) {
        const auto f=feed(machine,unknown,time);
        assert(f.status.stage==RingPatchStage::Leaving && f.patch.points.empty());
        assert(f.reason==RingFrameReason::BadInput);
    }
    assert(feed(machine,real390,520).features.outer_v.x>=0);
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
    leaving_guards(images[389]);
    std::cout<<"PASS directed left seed/current entry-shaped V/short loss/Unknown/gap guards\n"<<std::flush;
    RingDebugProcessor processor;
    std::array<unsigned,7> first{},count{},patch_count{},valid{};
    unsigned previous=0;
    bool exit_seen=false;
    std::uint64_t inner_missing_since=0;
    for(unsigned n=1;n<=images.size();++n) {
        const auto& image=images[n-1];const auto saved=image.clone();
        const auto time=1+static_cast<std::uint64_t>(std::llround((n-1)*1000./30));
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,time,25);
        const auto& ring=f.result.ring;const auto stage=stage_number(ring.status.stage);
        if(stage==6 && ring.features.outer_v.x>=0)exit_seen=true;
        assert(stage<=6 && ((previous==6 && stage==0) || (stage>=previous && stage<=previous+1)));
        if(stage!=previous) {
            if(stage==6)assert(inner_missing_since && time-inner_missing_since>=80);
            first[stage]=n;previous=stage;
        }
        ++count[stage];
        if(stage)assert(ring.status.side==RingSide::Left);
        if(ring.patch.reason==RingPatchReason::Ready)++patch_count[stage];
        if(f.result.guidance.result.valid)++valid[stage];
        const bool reacquired=std::string(f.result.selection_reason)=="LEFT_OUTER_REACQUIRED";
        const bool patched_inner=std::string(f.result.selection_reason)=="INNER_EXIT_PATCH" ||
            std::string(f.result.selection_reason)=="INNER_EXIT_VISIBLE_PATCH";
        if(stage>=1)check_guidance(image,f.result.guidance,ring.status.stage,n,time,
            reacquired || patched_inner || (stage==6 && exit_seen));
        if(stage==3 || stage==5) {
            assert(f.result.selected_route==RingRoute::Left);
            assert(f.result.selected_boundary==((reacquired || patched_inner)?RingSide::Right:RingSide::Left));
            assert(f.result.guidance.center==f.result.candidate_left.center);
            assert(f.result.candidate_right.center.empty());
            if(reacquired) {
                assert(stage==3 && ring.features.entry_v.x>=0);
                const auto count=observed_border_size(ring.outer_trace);
                assert(count>1 && ring.outer_trace.points.front()==ring.features.entry_v);
                assert(ring.outer_trace.points[1].x<ring.features.entry_v.x);
                for(std::size_t i=0;i<count;++i) {
                    const auto p=ring.outer_trace.points[i];
                    assert(p.x>=0 && p.x<160 && p.y>=25 && p.y<=92);
                    assert(road_pixel_at(image,p.x,p.y)==kRoadWhite && !vehicle_occluded(p.x,p.y,image.size()));
                    if(i) {
                        const auto d=p-ring.outer_trace.points[i-1];
                        assert(std::abs(d.x)<=1 && std::abs(d.y)<=1 && d!=cv::Point());
                    }
                }
            } else assert(ring.outer_trace.points.empty());
        }
        if(stage==2 || stage==6) {
            const bool straight=stage==2 || exit_seen;
            assert(f.result.selected_route==(straight?RingRoute::Straight:RingRoute::Left));
            assert(f.result.selected_boundary==(straight?RingSide::Right:RingSide::Left));
            assert(std::string(f.result.selection_reason)==(stage==2?"APPROACH_STRAIGHT":
                exit_seen?"EXIT_STRAIGHT":n>=345 && n<=347?"EXIT_TURN_LEFT_VISIBLE":"EXIT_TURN_LEFT") && !reacquired);
            assert(f.result.guidance.center==(straight?f.result.candidate_right.center:f.result.candidate_left.center));
            assert((straight?f.result.candidate_left.center:f.result.candidate_right.center).empty());
            assert(ring.outer_trace.points.empty());
        }
        if(stage==1 || stage==4)assert(ring.patch.points.empty());
        if(stage==4)assert(ring.reason==RingFrameReason::Ordinary);
        if(stage==2 && ring.reason==RingFrameReason::Ready)
            finite_patch(ring.patch,ring.features.a,ring.features.p);
        if(stage==3) {
            if(n<=159) {
                assert(ring.features.entry_v.x>=0 && ring.reason==RingFrameReason::Ready);
                finite_patch(ring.patch,{(f.start.right_x+159)*.5f,92},ring.features.entry_v);
            } else assert(ring.features.entry_v.x<0 && ring.patch.points.empty());
            if(!reacquired)assert(ring.outer_trace.points.empty()); // 直接左候选不重复从V扫描。
        }
        if(n==122)assert(stage==3 && ring.features.entry_v==cv::Point(77,45));
        if(stage==5 && n<=333) {
            assert(ring.features.inner_v.x>=0 && ring.reason==RingFrameReason::Ready);
            finite_patch(ring.patch,ring.features.inner_v,{0,58});
        }
        if(n==333)assert(stage==5 && cv::norm(ring.features.inner_v-cv::Point(106,85))<=2);
        if(stage==5 && n>=334) {
            assert(ring.features.inner_v.x<0 && ring.patch.points.empty());
            if(!inner_missing_since)inner_missing_since=time;
        }
        if(stage==6) {
            assert(ring.features.p.x<0 && !ring.features.p_held);
            if(n>=353 && n<=417) {
                assert(ring.features.outer_v.x>=0 && ring.reason==RingFrameReason::Ready);
                finite_patch(ring.patch,{float(f.start.left_x),float(f.start.y)},ring.features.outer_v);
            } else assert(ring.features.outer_v.x<0 && ring.patch.points.empty());
        }
        if(n==388)assert(ring.features.outer_v==cv::Point(57,49));
        if(n>=421)assert(stage==0);
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
    }
    assert(previous==0 && first[0]==421 && first[1]>0 && first[2]>first[1]);
    assert(first[3]==54 && patch_count[3]==106); // A于F51缺失且V可见，经过80ms确认。
    assert(first[4]>=163 && first[4]<=166 && count[4]>50);
    assert(first[5]>=233 && first[5]<=237);
    assert(first[6]>=337 && first[6]<=339);
    for(unsigned stage=1;stage<=6;++stage)assert(count[stage]>0);
    std::cout<<"PASS six stages; complete 456 raw frames; current V leaves before final exit; current pixels/targets immutable\n";
    std::cout<<"stage,first,frames,patches,valid_targets\n";
    for(unsigned stage=0;stage<=6;++stage)
        std::cout<<stage<<','<<first[stage]<<','<<count[stage]<<','<<patch_count[stage]<<','<<valid[stage]<<'\n';
}
