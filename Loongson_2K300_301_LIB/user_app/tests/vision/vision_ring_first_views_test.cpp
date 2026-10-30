#include "../../vision/vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr int kTop=25, kBottom=92, kTarget=55;
constexpr std::size_t kRecordingFrames=456, kBenchmarkFrames=137;

std::vector<cv::Mat> load_recording(const char* path) {
    std::ifstream input(path,std::ios::binary);
    std::vector<cv::Mat> images;
    for(;;) {
        cv::Mat image(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(image.data),19200);
        if(!input) break;
        images.push_back(std::move(image));
    }
    if(images.size()!=kRecordingFrames || input.gcount()!=0) {
        std::cerr<<"Expected exactly 456 complete 160x120 raw binary frames\n";
        return {};
    }
    return images;
}

std::uint64_t timestamp(std::size_t frame) {
    return 1+static_cast<std::uint64_t>(std::llround(frame*1000.0/30.0));
}

// 地面绕近端可见点旋转，再投回原相机；黑色填充不增加道路证据。
cv::Mat yaw_transform(const cv::Mat& H,const cv::Mat& inverse,int yaw) {
    std::vector<cv::Point2f> pivot;
    cv::perspectiveTransform(std::vector<cv::Point2f>{{80,89}},pivot,H);
    const double angle=yaw*CV_PI/180.0,c=std::cos(angle),s=std::sin(angle);
    const double x=pivot.front().x,y=pivot.front().y;
    const cv::Mat G=(cv::Mat_<double>(3,3)<<c,-s,x-c*x+s*y,s,c,y-s*x-c*y,0,0,1);
    return inverse*G*H;
}

struct Checks {
    unsigned failures=0;
    void require(bool ok,const char* message,int yaw,std::size_t frame) {
        if(ok) return;
        if(failures<20) std::cerr<<"FAIL yaw="<<yaw<<" frame="<<frame+1<<": "<<message<<'\n';
        ++failures;
    }
};

bool inside(cv::Point p,const cv::Mat& image) {
    return p.x>=0 && p.x<image.cols && p.y>=kTop && p.y<=kBottom;
}

void check_patch(const vision::RingPatchFrame& ring,const cv::Mat& image,
    Checks& checks,int yaw,std::size_t frame) {
    const auto a=ring.features.a,p=ring.features.p;
    const auto& points=ring.patch.points;
    const bool has_ap=a.x>=0 && p.x>=0;
    if(ring.reason==vision::RingFrameReason::Ready) {
        checks.require(has_ap && ring.patch.reason==vision::RingPatchReason::Ready && !points.empty(),
            "accepted current A/P must provide a finite patch",yaw,frame);
        if(points.empty()) return;
        const auto first=points.front(),last=points.back();
        checks.require((cv::norm(first-cv::Point2f(a))<1e-4 && cv::norm(last-cv::Point2f(p))<1e-4) ||
            (cv::norm(first-cv::Point2f(p))<1e-4 && cv::norm(last-cv::Point2f(a))<1e-4),
            "finite patch endpoints must match A/P",yaw,frame);
    }
    for(auto q:points) {
        const bool finite=std::isfinite(q.x) && std::isfinite(q.y);
        checks.require(finite,"patch contains nonfinite point",yaw,frame);
        if(!finite) continue;
        checks.require(inside({cvRound(q.x),cvRound(q.y)},image),"patch leaves active ROI",yaw,frame);
        if(has_ap) {
            const double dx=p.x-a.x,dy=p.y-a.y;
            checks.require(std::abs((q.x-a.x)*dy-(q.y-a.y)*dx)<1e-3 &&
                q.x>=std::min(a.x,p.x)-1e-4 && q.x<=std::max(a.x,p.x)+1e-4 &&
                q.y>=std::min(a.y,p.y)-1e-4 && q.y<=std::max(a.y,p.y)+1e-4,
                "patch must stay on the finite A-P segment",yaw,frame);
        }
    }
}

void check_center(const vision::GuidancePath& path,const cv::Mat& image,
    vision::PathSource expected_source,Checks& checks,int yaw,std::size_t frame) {
    cv::Point previous;
    bool have_previous=false;
    for(auto q:path.center) {
        const bool finite=std::isfinite(q.x) && std::isfinite(q.y);
        checks.require(finite,"center contains nonfinite point",yaw,frame);
        if(!finite) { have_previous=false;continue; }
        const cv::Point p(cvRound(q.x),cvRound(q.y));
        checks.require(inside(p,image),"center leaves active ROI",yaw,frame);
        if(!inside(p,image)) { have_previous=false;continue; }
        if(!have_previous) previous=p;
        cv::LineIterator line(image,previous,p,8);
        for(int n=0;n<line.count;++n,++line) {
            const auto pixel=line.pos();
            checks.require(**line==vision::kRoadWhite &&
                !vision::vehicle_occluded(pixel.x,pixel.y,image.size()),
                "center segment crosses black/unknown/vehicle pixels",yaw,frame);
        }
        previous=p;have_previous=true;
    }
    const auto& result=path.result;
    if(result.valid) {
        int target_y=81;
        cv::Point2f expected(-1,-1);
        for(auto p:path.center)if(cvRound(p.y)>=kTarget && cvRound(p.y)<target_y) {
            target_y=cvRound(p.y);expected=p;
        }
        checks.require(result.target_found && target_y<=80 && result.target_y==target_y &&
            result.center_x2==cvRound(expected.x*2) && result.source==expected_source,
            "stage2 valid target must be the farthest current selected-center row in 55..80",yaw,frame);
        const cv::Point target(cvRound(result.center_x2*0.5),result.target_y);
        for(int dx=-1;dx<=1;++dx)checks.require(inside(target+cv::Point(dx,0),image) &&
            vision::road_pixel_at(image,target.x+dx,target.y)==vision::kRoadWhite &&
            !vision::vehicle_occluded(target.x+dx,target.y,image.size()),
            "valid target requires three visible white road pixels",yaw,frame);
    }
}

void check_views(const std::vector<cv::Mat>& images,const cv::Mat& H,const cv::Mat& inverse,Checks& checks) {
    const auto config=vision::camera_debug_config();
    // 连续性统计原片前137帧中的AP阶段2；其后仍检查AP几何/白区，不能冒充全环验收。
    std::cout<<"sampling,yaw,source_prefix_frames,stage2,current_ap,patch_frames,center_frames,valid_centers,held_a,patch_gap_max\n";
    for(int sampling:{cv::INTER_NEAREST,cv::INTER_LINEAR}) {
    for(int yaw:{0,-5,5,-10,10,-15,15}) {
        vision::RingDebugProcessor processor;
        const auto transform=yaw_transform(H,inverse,yaw);
        unsigned stage2=0,ap=0,patch=0,center=0,valid=0,held=0,gap=0,max_gap=0;
        std::map<std::string,unsigned> initial_reasons;
        cv::Point previous_p(-1,-1);
        for(std::size_t i=0;i<images.size();++i) {
            const auto source_saved=images[i].clone();
            cv::Mat image;
            cv::warpPerspective(images[i],image,transform,images[i].size(),sampling,
                cv::BORDER_CONSTANT,cv::Scalar(0));
            cv::threshold(image,image,127,255,cv::THRESH_BINARY);
            image.rowRange(0,kTop).setTo(0);image.rowRange(kBottom+1,image.rows).setTo(0);
            const auto saved=image.clone();
            const auto f=processor.update(image,config,{},H,inverse,i+1,timestamp(i),kTop);
            if(i<50)++initial_reasons[f.reason];
            checks.require(cv::norm(images[i],source_saved,cv::NORM_INF)==0,
                "view generation changed the source frame",yaw,i);
            checks.require(cv::norm(image,saved,cv::NORM_INF)==0,"update changed the input frame",yaw,i);
            if(f.result.ring.status.stage!=vision::RingPatchStage::FirstSeen) { gap=0;continue; }
            const auto& ring=f.result.ring;
            check_patch(ring,image,checks,yaw,i);
            checks.require(f.result.selected_route==vision::RingRoute::Straight &&
                f.result.selected_boundary==vision::RingSide::Right && f.result.candidate_left.center.empty(),
                "stage2 must keep the straight route using its right boundary",yaw,i);
            check_center(f.result.guidance,image,vision::PathSource::RightNormal,checks,yaw,i);
            if(ring.patch.points.size()>1) {
                const auto a=ring.patch.points.front(),b=ring.patch.points.back();
                for(auto p:f.result.guidance.center) if(p.y>=b.y && p.y<=a.y)
                    checks.require((p.x-1-a.x)*(a.y-b.y)>(b.x-a.x)*(a.y-p.y),
                        "stage2 center must remain on the road side of AP",yaw,i);
            }
            if(i>=kBenchmarkFrames)continue;
            ++stage2;
            if(ring.features.a.x>=0 && ring.features.p.x>=0) ++ap;
            if(!ring.patch.points.empty()) { ++patch;gap=0; }
            else {
                ++gap;max_gap=std::max(max_gap,gap);
                if(gap==1 && i<137)std::cerr<<"missing yaw="<<yaw<<" frame="<<i+1<<" previous P="<<previous_p
                    <<" A="<<ring.features.a<<" reason="<<static_cast<unsigned>(ring.reason)
                    <<" outer="<<f.right.points.size()<<'/'<<vision::observed_border_size(f.right)
                    <<" invalid="<<f.right.invalid_samples<<" stop="<<int(f.right.stop_reason)
                    <<" last="<<(f.right.points.empty()?cv::Point(-1,-1):f.right.points.back())<<'\n';
            }
            if(ring.features.p.x>=0)previous_p=ring.features.p;
            if(!f.result.guidance.center.empty()) ++center;
            if(f.result.guidance.result.valid) ++valid;
            if(ring.features.a_held) ++held;
        }
        std::cout<<(sampling==cv::INTER_NEAREST?"nearest":"linear")<<','<<yaw<<','<<kBenchmarkFrames<<','<<stage2<<','<<ap<<','<<patch<<','<<center<<','
            <<valid<<','<<held<<','<<max_gap<<'\n';
        if(!stage2) {
            std::cerr<<"initial yaw="<<yaw;
            for(const auto& reason:initial_reasons)std::cerr<<' '<<reason.first<<'='<<reason.second;
            std::cerr<<'\n';
        }
        checks.require(stage2>0,"view never entered the AP stage 2",yaw,0);
        checks.require(patch==stage2,"stage2 patch drops within the labelled source prefix",yaw,0);
    }
    }
}

void hash_border(std::uint64_t& hash,const vision::BorderTrace& border) {
    const auto mix=[&](std::uint64_t value) { hash^=value;hash*=1099511628211ULL; };
    const auto count=vision::observed_border_size(border);
    mix(count);
    for(std::size_t i=0;i<count;++i) {
        mix(static_cast<std::uint64_t>(border.points[i].x));
        mix(static_cast<std::uint64_t>(border.points[i].y));
    }
}

int benchmark(const std::vector<cv::Mat>& images,const cv::Mat& H,const cv::Mat& inverse) {
    constexpr int warmup=2,rounds=40;
    const auto config=vision::camera_debug_config();
    std::vector<cv::Mat> cropped;
    for(const auto& source:images) {
        auto image=source.clone();image.rowRange(0,kTop).setTo(0);
        image.rowRange(kBottom+1,image.rows).setTo(0);cropped.push_back(std::move(image));
    }
    std::vector<double> times,other_times;times.reserve(kBenchmarkFrames*rounds);
    std::uint64_t checksum=14695981039346656037ULL;
    for(int round=-warmup;round<rounds;++round) {
        vision::RingDebugProcessor processor;
        for(std::size_t i=0;i<kBenchmarkFrames;++i) {
            const auto begin=std::chrono::steady_clock::now();
            const auto f=processor.update(cropped[i],config,{},H,inverse,i+1,timestamp(i),kTop);
            const auto end=std::chrono::steady_clock::now();
            if(round<0) continue;
            const double elapsed=std::chrono::duration<double,std::micro>(end-begin).count();
            if(f.result.ring.status.stage==vision::RingPatchStage::FirstSeen) times.push_back(elapsed);
            else other_times.push_back(elapsed);
            // 校验与统计均在计时区间外；不含绘图、JSON和测试视角变换。
            hash_border(checksum,f.left);hash_border(checksum,f.right);
        }
    }
    if(times.empty()) { std::cerr<<"No stage2 updates to benchmark\n";return 1; }
    const double mean=std::accumulate(times.begin(),times.end(),0.0)/times.size();
    std::sort(times.begin(),times.end());
    std::sort(other_times.begin(),other_times.end());
    const auto percentile=[&](double p) { return times[static_cast<std::size_t>(std::ceil(p*times.size()))-1]; };
    const double other_mean=std::accumulate(other_times.begin(),other_times.end(),0.0)/other_times.size();
    std::cout<<"rounds,stage2_updates,median_us,p95_us,mean_us,border_checksum,other_updates,other_median_us,other_p95_us,other_mean_us,all_mean_us\n"<<rounds<<','<<times.size()<<','
        <<std::fixed<<std::setprecision(3)<<percentile(.5)<<','<<percentile(.95)<<','<<mean<<','<<checksum<<','
        <<other_times.size()<<','<<other_times[other_times.size()/2]<<','
        <<other_times[static_cast<std::size_t>(std::ceil(.95*other_times.size()))-1]<<','<<other_mean<<','
        <<(mean*times.size()+other_mean*other_times.size())/(times.size()+other_times.size())<<'\n';
    return 0;
}
}

int main(int argc,char** argv) {
    static_assert(static_cast<unsigned>(vision::RingPatchStage::FirstSeen)==2,"AP views are stage 2");
    if(argc!=2 && !(argc==3 && std::string(argv[2])=="--benchmark")) {
        std::cerr<<"Usage: vision_ring_first_views_test INPUT_456_FRAMES.bin [--benchmark]\n";
        return 2;
    }
    const auto images=load_recording(argv[1]);if(images.empty()) return 2;
    const auto H=vision::make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;
    if(H.empty() || !cv::invert(H,inverse)) return 2;
    if(argc==3) return benchmark(images,H,inverse);
    Checks checks;check_views(images,H,inverse,checks);
    if(checks.failures) {
        std::cerr<<"FAIL: "<<checks.failures<<" stage2 geometric/white-road checks\n";
        return 1;
    }
    std::cout<<"PASS: seven synthetic ground-plane yaw views; statistics are not real-angle/whole-ring acceptance\n";
}
