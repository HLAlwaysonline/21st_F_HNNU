#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr int kTop=25,kBottom=92;
constexpr unsigned kFrames=456,kFirstReference=121,kLastReference=159;
// Two observed rows below the tip are required. Reserve one additional pixel for
// warp/raster rounding: projected y<=89 keeps the two support rows inside row 92
// under a one-pixel displacement of the visible raster tip.
// This geometric grouping never depends on whether the production detector succeeds.
constexpr int kSupportProjectionYMax=kBottom-3;
constexpr unsigned kConfirmPrefixEnd=kFirstReference+2;
constexpr unsigned kExitDeadline=180;

std::uint64_t timestamp(unsigned frame) {
    return 1+static_cast<std::uint64_t>(std::llround((frame-1)*1000.0/30.0));
}

struct Checks {
    unsigned failures=0;
    void require(bool ok,const char* message,int sampling,int yaw,unsigned frame) {
        if(ok)return;
        if(failures<40)std::cerr<<"FAIL sampling="<<(sampling==cv::INTER_NEAREST?"nearest":"linear")
            <<" yaw="<<yaw<<" F"<<frame<<": "<<message<<'\n';
        ++failures;
    }
};

std::vector<cv::Mat> load_recording(const char* path) {
    std::ifstream input(path,std::ios::binary);
    std::vector<cv::Mat> images;
    for(;;) {
        cv::Mat image(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(image.data),19200);
        if(!input)break;
        images.push_back(std::move(image));
    }
    if(images.size()!=kFrames || input.gcount()!=0) {
        std::cerr<<"Expected exactly 456 complete 160x120 raw binary frames\n";
        return {};
    }
    return images;
}

void crop(cv::Mat& image) {
    image.rowRange(0,kTop).setTo(0);
    image.rowRange(kBottom+1,image.rows).setTo(0);
}

bool inside(cv::Point2f p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x>=0 && p.x<=159 &&
        p.y>=kTop && p.y<=kBottom;
}

cv::Mat yaw_transform(const cv::Mat& H,const cv::Mat& inverse,int yaw) {
    std::vector<cv::Point2f> pivot;
    cv::perspectiveTransform(std::vector<cv::Point2f>{{80,89}},pivot,H);
    const double angle=yaw*CV_PI/180.0,c=std::cos(angle),s=std::sin(angle);
    const double x=pivot.front().x,y=pivot.front().y;
    const cv::Mat rotation=(cv::Mat_<double>(3,3)<<c,-s,x-c*x+s*y,s,c,y-s*x-c*y,0,0,1);
    return inverse*rotation*H;
}

void check_patch(const vision::RingDebugFrame& frame,Checks& checks,int sampling,int yaw,unsigned n) {
    const auto& ring=frame.result.ring;
    const auto& points=ring.patch.points;
    if(points.empty())return;
    const bool left=ring.status.side==vision::RingSide::Left;
    const cv::Point2f midpoint(left?(frame.start.right_x+159)*.5f:frame.start.left_x*.5f,kBottom);
    const cv::Point2f v(ring.features.entry_v);
    checks.require(ring.reason==vision::RingFrameReason::Ready &&
        ring.patch.reason==vision::RingPatchReason::Ready &&
        ring.patch.boundary==(left?vision::RingSide::Right:vision::RingSide::Left),
        "stage3 patch must be accepted on the outer boundary",sampling,yaw,n);
    checks.require(cv::norm(points.front()-midpoint)<1e-4 && cv::norm(points.back()-v)<1e-4,
        "stage3 endpoints must preserve the exact half-pixel midpoint and current V",sampling,yaw,n);
    const double dx=v.x-midpoint.x,dy=v.y-midpoint.y;
    for(std::size_t i=0;i<points.size();++i) {
        const auto p=points[i];
        checks.require(inside(p),"stage3 patch leaves the active ROI or is nonfinite",sampling,yaw,n);
        checks.require(std::abs((p.x-midpoint.x)*dy-(p.y-midpoint.y)*dx)<1e-2 &&
            p.x>=std::min(midpoint.x,v.x)-1e-4 && p.x<=std::max(midpoint.x,v.x)+1e-4 &&
            p.y>=std::min(midpoint.y,v.y)-1e-4 && p.y<=std::max(midpoint.y,v.y)+1e-4,
            "stage3 patch must remain on its finite midpoint-to-V segment",sampling,yaw,n);
        if(i)checks.require(points[i-1].y==p.y+1,
            "stage3 patch rows must remain ordered and contiguous",sampling,yaw,n);
    }
}

void check_center(const vision::GuidancePath& path,const cv::Mat& image,
    vision::PathSource expected_source,Checks& checks,int sampling,int yaw,unsigned n) {
    cv::Point previous;
    bool have_previous=false;
    for(const auto p:path.center) {
        checks.require(inside(p),"stage3 center leaves the active ROI or is nonfinite",sampling,yaw,n);
        if(!inside(p)) {have_previous=false;continue;}
        const cv::Point pixel(cvRound(p.x),cvRound(p.y));
        for(int dx=-1;dx<=1;++dx)checks.require(
            vision::road_pixel_at(image,pixel.x+dx,pixel.y)==vision::kRoadWhite &&
            !vision::vehicle_occluded(pixel.x+dx,pixel.y,image.size()),
            "stage3 center requires three visible white pixels",sampling,yaw,n);
        if(!have_previous)previous=pixel;
        cv::LineIterator line(image,previous,pixel,8);
        for(int i=0;i<line.count;++i,++line)checks.require(**line==vision::kRoadWhite &&
            !vision::vehicle_occluded(line.pos().x,line.pos().y,image.size()),
            "stage3 center connection crosses black/unknown/vehicle pixels",sampling,yaw,n);
        previous=pixel;have_previous=true;
    }
    if(!path.result.valid)return;
    int target_y=81;
    cv::Point2f expected(-1,-1);
    for(auto p:path.center)if(cvRound(p.y)>=55 && cvRound(p.y)<target_y) {
        target_y=cvRound(p.y);expected=p;
    }
    checks.require(target_y<=80 && path.result.target_found &&
        path.result.target_y==target_y && path.result.center_x2==cvRound(2*expected.x) &&
        path.result.source==expected_source,
        "valid stage3 target must use the farthest current left-center row in 55..80",sampling,yaw,n);
    const cv::Point pixel(cvRound(path.result.center_x2*.5f),path.result.target_y);
    for(int dx=-1;dx<=1;++dx)checks.require(
        vision::road_pixel_at(image,pixel.x+dx,pixel.y)==vision::kRoadWhite &&
        !vision::vehicle_occluded(pixel.x+dx,pixel.y,image.size()),
        "valid stage3 target requires three visible white pixels",sampling,yaw,n);
}

std::vector<cv::Point2f> canonical_reference(const std::vector<cv::Mat>& images,
    const cv::Mat& H,const cv::Mat& inverse,Checks& checks) {
    // A replay-derived geometric reference, checked against separately identified source V points.
    // It measures view sensitivity; it is not a replacement for manual per-frame ground truth.
    std::vector<cv::Point2f> reference(images.size(),{-1,-1});
    vision::RingDebugProcessor processor;
    bool known_middle=false;
    for(unsigned n=1;n<=images.size();++n) {
        auto image=images[n-1].clone();crop(image);
        const auto saved=image.clone();
        const auto f=processor.update(image,vision::camera_debug_config(),{},H,inverse,n,timestamp(n),kTop);
        checks.require(cv::norm(image,saved,cv::NORM_INF)==0,
            "canonical replay changed its input frame",cv::INTER_NEAREST,0,n);
        if(n<kFirstReference || n>kLastReference)continue;
        checks.require(f.result.ring.status.stage==vision::RingPatchStage::InitialEntry &&
            f.result.ring.features.entry_v.x>=0 && !f.result.ring.patch.points.empty(),
            "canonical reference interval requires current stage3 V and patch",cv::INTER_NEAREST,0,n);
        const auto v=f.result.ring.features.entry_v;
        if(v.x<0)continue;
        reference[n-1]=cv::Point2f(v);
        if(cv::norm(v-cv::Point(90,55))<=2)known_middle=true;
        if(n==122)checks.require(v==cv::Point(77,45),
            "F122 reference must identify the upper black-branch V",cv::INTER_NEAREST,0,n);
        if(n==124)checks.require(cv::norm(v-cv::Point(78,47))<=1,
            "F124 reference differs from the independently identified V",cv::INTER_NEAREST,0,n);
        if(n==159)checks.require(cv::norm(v-cv::Point(123,87))<=2,
            "F159 reference differs from the independently identified V",cv::INTER_NEAREST,0,n);
    }
    checks.require(known_middle,"canonical reference never passes the known V near (90,55)",
        cv::INTER_NEAREST,0,kFirstReference);
    return reference;
}

void check_views(const std::vector<cv::Mat>& images,const std::vector<cv::Point2f>& reference,
    const cv::Mat& H,const cv::Mat& inverse,Checks& checks) {
    std::cout<<"sampling,yaw,total_frames,source_reference_frames,reference_in_roi,reference_supported,"
        "support_projection_y_max,stage3_with_reference,reference_not_stage3,confirm_prefix_not_stage3,"
        "reference_patches,reference_v_within4,reference_valid55to80,supported_patches,supported_v_within4,"
        "supported_valid55to80,coverage_gap_max,"
        "all_stage3_frames,all_stage3_patches,all_stage3_valid55to80,first_stage3,first_exit4,"
        "last_valid_v_x,last_valid_v_y\n";
    for(int sampling:{cv::INTER_NEAREST,cv::INTER_LINEAR})for(int yaw:{0,-5,5,-10,10,-15,15}) {
        vision::RingDebugProcessor processor;
        const auto transform=yaw_transform(H,inverse,yaw);
        std::vector<cv::Point2f> projected;
        cv::perspectiveTransform(reference,projected,transform);
        unsigned visible=0,in_stage3=0,not_stage3=0,patches=0,near_reference=0,valid_dynamic=0,gap=0,max_gap=0;
        unsigned supported=0,supported_patches=0,supported_near=0,supported_valid_dynamic=0,confirm_prefix=0;
        unsigned all_second=0,all_patches=0,all_valid=0;
        unsigned first_second=0,first_exit=0;
        cv::Point last_valid_v(-1,-1);
        for(unsigned n=1;n<=images.size();++n) {
            const auto source_saved=images[n-1].clone();
            cv::Mat image;
            cv::warpPerspective(images[n-1],image,transform,images[n-1].size(),sampling,
                cv::BORDER_CONSTANT,cv::Scalar(0));
            cv::threshold(image,image,127,255,cv::THRESH_BINARY);crop(image);
            const auto saved=image.clone();
            const auto f=processor.update(image,vision::camera_debug_config(),{},H,inverse,n,timestamp(n),kTop);
            checks.require(cv::norm(images[n-1],source_saved,cv::NORM_INF)==0,
                "view generation changed the source frame",sampling,yaw,n);
            checks.require(cv::norm(image,saved,cv::NORM_INF)==0,
                "stage3 update changed the view frame",sampling,yaw,n);
            const auto& ring=f.result.ring;
            const bool second=ring.status.stage==vision::RingPatchStage::InitialEntry;
            if(second && !first_second)first_second=n;
            if(first_second && !first_exit && ring.status.stage==vision::RingPatchStage::Inside)
                first_exit=n;
            if(second && !first_exit && ring.reason==vision::RingFrameReason::Ready &&
                ring.features.entry_v.x>=0)last_valid_v=ring.features.entry_v;
            if(sampling==cv::INTER_NEAREST && yaw==-15 && n==104)
                // The real tip has an 8-connected black path above it; a one-pixel notch
                // must not make the tracker switch to the ordinary stair at (46,43).
                checks.require(second && ring.features.entry_v==cv::Point(57,43) &&
                    ring.reason==vision::RingFrameReason::Ready && !ring.patch.points.empty(),
                    "F104 nearest -15 must retain the real V at (57,43)",sampling,yaw,n);
            if(second) {
                ++all_second;all_patches+=!ring.patch.points.empty();all_valid+=f.result.guidance.result.valid;
                const bool reacquired=std::string(f.result.selection_reason)=="LEFT_OUTER_REACQUIRED";
                checks.require(f.result.selected_route==vision::RingRoute::Left &&
                    f.result.selected_boundary==(reacquired?vision::RingSide::Right:vision::RingSide::Left) &&
                    f.result.guidance.center==f.result.candidate_left.center &&
                    f.result.candidate_right.center.empty(),
                    "stage3 must keep the selected left route and report its actual reference side",sampling,yaw,n);
                if(reacquired) {
                    const auto count=vision::observed_border_size(ring.outer_trace);
                    checks.require(count>1 && ring.features.entry_v.x>=0 &&
                        ring.outer_trace.points.front()==ring.features.entry_v &&
                        f.result.guidance.result.valid,
                        "reacquisition must start at the current V and produce a valid same-branch route",sampling,yaw,n);
                    if(count>1)checks.require(ring.outer_trace.points[1].x<ring.features.entry_v.x,
                        "reacquired outer boundary must initially sweep left of the current V",sampling,yaw,n);
                    for(std::size_t i=0;i<count;++i) {
                        const auto p=ring.outer_trace.points[i];
                        checks.require(inside(cv::Point2f(p)) &&
                            vision::road_pixel_at(image,p.x,p.y)==vision::kRoadWhite &&
                            !vision::vehicle_occluded(p.x,p.y,image.size()),
                            "reacquired boundary requires current visible white ROI pixels",sampling,yaw,n);
                        if(i) {
                            const auto d=p-ring.outer_trace.points[i-1];
                            checks.require(std::abs(d.x)<=1 && std::abs(d.y)<=1 && d!=cv::Point(),
                                "reacquired boundary cannot jump or bridge a missing segment",sampling,yaw,n);
                        }
                    }
                } else checks.require(ring.outer_trace.points.empty(),
                    "a usable original left boundary must avoid a second V-seeded sweep",sampling,yaw,n);
                check_patch(f,checks,sampling,yaw,n);
                check_center(f.result.guidance,image,reacquired?vision::PathSource::RightNormal:
                    vision::PathSource::LeftNormal,checks,sampling,yaw,n);
            }
            if(n<kFirstReference || n>kLastReference || reference[n-1].x<0 || !inside(projected[n-1])) {
                gap=0;continue;
            }
            ++visible;
            const bool has_support=projected[n-1].y<=kSupportProjectionYMax;
            supported+=has_support;
            if(second) {
                ++in_stage3;
                const bool patch=ring.features.entry_v.x>=0 &&
                    ring.reason==vision::RingFrameReason::Ready && !ring.patch.points.empty();
                if(has_support)checks.require(patch,
                    "fully supported reference V lost its current stage3 patch",sampling,yaw,n);
                if(patch) {
                    ++patches;
                    supported_patches+=has_support;
                    const double distance=cv::norm(cv::Point2f(ring.features.entry_v)-projected[n-1]);
                    near_reference+=distance<=4;
                    supported_near+=has_support && distance<=4;
                    if(has_support && distance>4 && checks.failures<40)std::cerr<<"  detected="<<ring.features.entry_v
                        <<" projected="<<projected[n-1]<<" distance="<<distance<<'\n';
                    if(has_support)checks.require(distance<=4,
                        "tracked V differs from the projected upper-branch reference",sampling,yaw,n);
                    if(distance<=4)gap=0;
                    else ++gap;
                } else ++gap;
                valid_dynamic+=f.result.guidance.result.valid;
                supported_valid_dynamic+=has_support && f.result.guidance.result.valid;
            } else {
                ++not_stage3;++gap;
                if(n<=kConfirmPrefixEnd)++confirm_prefix;
                if(has_support)checks.require(n<=kConfirmPrefixEnd,
                    "fully supported reference frames after F123 must actually enter stage3",sampling,yaw,n);
            }
            max_gap=std::max(max_gap,gap);
        }
        std::cout<<(sampling==cv::INTER_NEAREST?"nearest":"linear")<<','<<yaw<<','<<images.size()<<','
            <<kLastReference-kFirstReference+1<<','<<visible<<','<<supported<<','<<kSupportProjectionYMax<<','
            <<in_stage3<<','<<not_stage3<<','<<confirm_prefix<<','<<patches<<','<<near_reference<<','<<valid_dynamic<<','
            <<supported_patches<<','<<supported_near<<','<<supported_valid_dynamic<<','<<max_gap<<','
            <<all_second<<','<<all_patches<<','<<all_valid<<','<<first_second<<','<<first_exit<<','
            <<last_valid_v.x<<','<<last_valid_v.y<<'\n';
        checks.require(visible>0,"no projected reference remains in the active ROI",sampling,yaw,kFirstReference);
        checks.require(supported>0,"no reference has the conservative two-row support",sampling,yaw,kFirstReference);
        checks.require(first_second>0,"view never entered stage3",sampling,yaw,kFirstReference);
        checks.require(first_exit>kLastReference && first_exit<=kExitDeadline,
            "the first stage3 lifecycle must reach stage4 after F159 and no later than F180",
            sampling,yaw,kExitDeadline);
    }
}
}

int main(int argc,char** argv) {
    static_assert(static_cast<unsigned>(vision::RingPatchStage::InitialEntry)==3,"entry views are stage 3");
    if(argc!=2) {
        std::cerr<<"Usage: vision_ring_second_views_test INPUT_456_FRAMES.bin\n";return 2;
    }
    const auto images=load_recording(argv[1]);if(images.empty())return 2;
    const auto H=vision::make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;if(H.empty() || !cv::invert(H,inverse))return 2;
    Checks checks;
    const auto reference=canonical_reference(images,H,inverse,checks);
    check_views(images,reference,H,inverse,checks);
    if(checks.failures) {
        std::cerr<<"FAIL: "<<checks.failures<<" stage3 view/reference/white-road checks\n";return 1;
    }
    std::cout<<"PASS: stage3 finite midpoint-to-V and white-road checks over two samplings and seven synthetic "
        "ground-plane yaw views; coverage is reported against the source interval, not only detected V. "
        "Full-support coverage uses projected y<=89; only F121-F123 may await entry confirmation. "
        "Unsupported ROI-edge references remain in the coverage counters. "
        "This is not real-angle, board-performance, or whole-ring acceptance.\n";
}
