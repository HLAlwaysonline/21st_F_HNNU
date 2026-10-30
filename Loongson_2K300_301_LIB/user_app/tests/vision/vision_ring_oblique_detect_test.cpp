#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==3);
    std::ifstream raw(argv[1],std::ios::binary);assert(raw);
    raw.seekg(10*19200);cv::Mat source(120,160,CV_8UC1);
    raw.read(reinterpret_cast<char*>(source.data),19200);assert(raw);cv::flip(source,source,1);
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));std::vector<cv::Point2f> pivot;
    cv::perspectiveTransform(std::vector<cv::Point2f>{{80,89}},pivot,H);
    unsigned failures=0;
    for(int yaw:{-30,-25,-20,-15,-10,0,10,15,25})for(bool mirror:{false,true}) {
        const double a=yaw*CV_PI/180,c=std::cos(a),s=std::sin(a),x=pivot[0].x,y=pivot[0].y;
        const cv::Mat G=(cv::Mat_<double>(3,3)<<c,-s,x-c*x+s*y+(yaw==25?-60:0),s,c,y-s*x-c*y,0,0,1);
        cv::Mat image;cv::warpPerspective(source,image,inverse*G*H,source.size(),cv::INTER_NEAREST);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        if(mirror)cv::flip(image,image,1);
        const auto saved=image.clone();
        RingDebugProcessor debug;MainPathProcessor main;RingDebugFrame frame;
        // 先走无黑岛的左弯，再接右环；镜像用右弯接左环，不能靠重置状态通过。
        cv::Mat bend(120,160,CV_8UC1,cv::Scalar(0));
        for(int row=25;row<=92;++row) {
            const double t=(92-row)/67.;const int center=cvRound(80-55*t*t),half=cvRound(26-10*t);
            bend.row(row).colRange(std::max(0,center-half),std::min(160,center+half+1)).setTo(255);
        }
        if(mirror)cv::flip(bend,bend,1);
        for(unsigned i=0;i<10;++i) {
            assert(!debug.update(bend,camera_debug_config(),{},H,inverse,i+1,1+i*33,25).result.active());
            assert(!main.update(bend,camera_debug_config(),H,inverse,i+1,1+i*33,25).ring.active());
        }
        for(unsigned i=0;i<5;++i) {
            frame=debug.update(image,camera_debug_config(),{},H,inverse,i+11,331+i*33,25);
            const auto actual=main.update(image,camera_debug_config(),H,inverse,i+11,331+i*33,25);
            assert(actual.ring.ring.status.stage==frame.result.ring.status.stage);
            if(actual.ring.active())assert(!actual.ring.guidance.result.ring_debug);
        }
        const bool accepted=frame.result.ring.status.side==(mirror?RingSide::Left:RingSide::Right) &&
            frame.result.ring.status.stage==RingPatchStage::Discover;
        std::cout<<"yaw="<<yaw<<" mirror="<<mirror<<" classified="<<accepted<<'\n';
        if(!accepted)++failures;
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        if(yaw==25) {
            for(unsigned i=5;i<10;++i) {
                frame=debug.update(image,camera_debug_config(),{},H,inverse,i+11,331+i*33,25);
                const auto actual=main.update(image,camera_debug_config(),H,inverse,i+11,331+i*33,25);
                assert(actual.ring.ring.status.stage==frame.result.ring.status.stage);
                if(i>=7)assert(frame.result.ring.status.stage==RingPatchStage::FirstSeen &&
                    frame.result.ring.features.p.x>=0 && frame.result.ring.patch.points.size()>1);
            }
            for(int value:{kRoadBlack,kRoadInvalid}) {
                auto incomplete=saved.clone();
                incomplete.col(mirror?0:159).rowRange(25,93).setTo(value);
                RingPatchMachine rejected;
                const auto st=find_start_line(incomplete,camera_debug_config().bottom_skip,camera_debug_config().min_width);
                BorderTrace l,r;trace_borders(incomplete,st,l,r,25);
                for(unsigned i=0;i<5;++i)assert(rejected.update(incomplete,st,l,r,1+i*33,25).status.stage==RingPatchStage::Normal);
            }
        }
        // 同一入口移除封闭黑岛：不能仅靠A拐角把普通弯/岔路识别成环岛。
        cv::Mat labels,stats,centers;
        const int count=cv::connectedComponentsWithStats(image==0,labels,stats,centers);
        for(int i=1;i<count;++i) {
            const int x0=stats.at<int>(i,cv::CC_STAT_LEFT),y0=stats.at<int>(i,cv::CC_STAT_TOP),
                w=stats.at<int>(i,cv::CC_STAT_WIDTH),h=stats.at<int>(i,cv::CC_STAT_HEIGHT);
            if(x0>=0 && x0+w<=160 && y0>25 && y0+h<93)image.setTo(255,labels==i);
        }
        RingPatchMachine negative;
        const auto start=find_start_line(image,camera_debug_config().bottom_skip,camera_debug_config().min_width);
        BorderTrace left,right;trace_borders(image,start,left,right,25);
        for(unsigned i=0;i<5;++i)assert(negative.update(image,start,left,right,1+i*33,25).status.stage==RingPatchStage::Normal);
    }
    for(bool mirror:{false,true}) {
        MainPathProcessor negative;std::ifstream cross(argv[2],std::ios::binary);assert(cross);
        for(unsigned i=0;i<162;++i) {
            cv::Mat image(120,160,CV_8UC1);cross.read(reinterpret_cast<char*>(image.data),19200);assert(cross);
            image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);if(mirror)cv::flip(image,image,1);
            assert(!negative.update(image,camera_debug_config(),H,inverse,i+1,1+i*33,25).ring.active());
        }
    }
    assert(!failures);
    std::cout<<"PASS: oblique visible-island detection, actual main/debug, missing-island and cross negatives\n";
}
