#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
void continuous(const cv::Mat& image,const vision::GuidancePath& path) {
    assert(path.result.valid && path.result.target_found && path.center.size()>2);
    assert(path.result.target_y>=55 && path.result.target_y<=80);
    for(std::size_t i=0;i<path.center.size();++i) {
        const auto p=path.center[i];
        for(int dx=-1;dx<=1;++dx) {
            assert(vision::road_pixel_at(image,cvRound(p.x)+dx,cvRound(p.y))==vision::kRoadWhite);
            assert(!vision::vehicle_occluded(cvRound(p.x)+dx,cvRound(p.y),image.size()));
        }
        if(i)assert(cv::norm(p-path.center[i-1])<=1.5);
    }
}
}
int main(int argc,char**argv) {
    using namespace vision;assert(argc==2);std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));RingDebugProcessor processor;
    for(unsigned n=1;n<=241;++n) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto f=processor.update(image,camera_debug_config(),{},H,inverse,n,
            1+std::llround((n-1)*1000./30),25);
        if(n!=241)continue;
        assert(f.result.ring.status.stage==RingPatchStage::InnerExit);
        // 原始F241的内V向左下移动，近端道路左侧出画，保留真实右边界。
        for(int dy:{0,4,8,12})for(int dx:{0,-4,-8}) {
            cv::Mat clipped;const cv::Mat M=(cv::Mat_<double>(2,3)<<1,0,dx,0,1,dy);
            cv::warpAffine(image,clipped,M,image.size(),cv::INTER_NEAREST);
            cv::rectangle(clipped,{0,64},{40,92},cv::Scalar(kRoadWhite),cv::FILLED);
            clipped.rowRange(0,25).setTo(0);clipped.rowRange(93,120).setTo(0);
            const auto saved=clipped.clone();auto copy=processor;
            const auto q=copy.update(clipped,camera_debug_config(),{},H,inverse,242,8034,25);
            assert(q.result.ring.features.inner_v==cv::Point(14+dx,51+dy));
            assert(q.result.ring.patch.reason==RingPatchReason::Ready);
            if(!q.result.guidance.result.valid)std::cerr<<"inner V visible, patch present, but center lost: "<<q.reason<<'\n';
            continuous(clipped,q.result.guidance);
            assert(q.result.selected_route==RingRoute::Left && q.result.selected_boundary==RingSide::Right);
            const auto& points=q.result.ring.patch.points;
            assert(points.front()==cv::Point2f(0,58) || points.back()==cv::Point2f(0,58));
            const auto a=points.front(),b=points.back();
            for(auto p:q.result.guidance.center)if(p.y>=b.y && p.y<=a.y) {
                if(a.y!=b.y)assert((p.x+1-a.x)*(a.y-b.y)<(b.x-a.x)*(a.y-p.y));
                else assert(p.x+1<std::min(a.x,b.x) || p.x-1>std::max(a.x,b.x));
            }
            assert(cv::norm(clipped,saved,cv::NORM_INF)==0);
            for(int value:{kRoadBlack,kRoadInvalid}) {
                auto blocked=clipped.clone();blocked.row(82).setTo(value);auto trial=processor;
                const auto bad=trial.update(blocked,camera_debug_config(),{},H,inverse,242,8034,25);
                assert(!bad.result.guidance.result.valid);
            }
        }
    }
    std::cout<<"PASS: current inner V plus finite exit patch participates in continuous white-road center, clipped left boundary\n";
}
