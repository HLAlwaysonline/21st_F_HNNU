#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==4);
    const auto config=camera_debug_config();
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    for(bool mirror:{false,true}) {
        std::ifstream raw(argv[1],std::ios::binary);assert(raw);cv::Mat image(120,160,CV_8UC1);
        raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);if(mirror)cv::flip(image,image,1);
        const auto saved=image.clone();MainPathProcessor main;RingDebugProcessor debug;
        for(unsigned i=0;i<5;++i) {
            const auto m=main.update(image,config,H,inverse,i+1,1+i*33,25);
            const auto d=debug.update(image,config,{},H,inverse,i+1,1+i*33,25);
            assert(m.ring.ring.status.stage==d.result.ring.status.stage);
            if(i>=3) {
                assert(m.ring.ring.status.stage==RingPatchStage::Discover);
                assert(m.ring.ring.status.side==(mirror?RingSide::Left:RingSide::Right));
                assert(m.ring.guidance.result.valid && !m.ring.guidance.result.ring_debug);
            }
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        // 没有黑岛时，圆缓拐角和前弯本身不能成为环岛证据。
        cv::Mat labels,stats,centers;
        const int components=cv::connectedComponentsWithStats(image==0,labels,stats,centers);
        for(int i=1;i<components;++i) {
            const int x=stats.at<int>(i,cv::CC_STAT_LEFT),y=stats.at<int>(i,cv::CC_STAT_TOP),
                w=stats.at<int>(i,cv::CC_STAT_WIDTH),h=stats.at<int>(i,cv::CC_STAT_HEIGHT);
            if(x>0 && x+w<160 && y>25 && y+h<93)image.setTo(255,labels==i);
        }
        MainPathProcessor ordinary;
        for(unsigned i=0;i<5;++i)assert(!ordinary.update(image,config,H,inverse,i+1,1+i*33,25).ring.active());
    }
    for(double fps:{9.766,30.,120.}) {
        MainPathProcessor main;RingDebugProcessor debug;std::ifstream raw(argv[1],std::ios::binary);assert(raw);
        unsigned n=0,active=0;cv::Mat image(120,160,CV_8UC1);
        while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
            const auto saved=image.clone();const auto time=1+std::llround(n*1000./fps);++n;
            const auto m=main.update(image,config,H,inverse,n,time,25);
            const auto d=debug.update(image,config,{},H,inverse,n,time,25);
            assert(m.ring.ring.status.stage==d.result.ring.status.stage);
            if(m.ring.active()) {
                ++active;assert(m.ring.ring.status.side==RingSide::Right);
                assert(m.ring.guidance.center==d.result.guidance.center && !m.ring.guidance.result.ring_debug);
            }
            assert(cv::norm(image,saved,cv::NORM_INF)==0);
        }
        assert(n==297 && active>250);
    }
    for(int file=2;file<argc;++file)for(bool mirror:{false,true}) {
        MainPathProcessor negative;std::ifstream raw(argv[file],std::ios::binary);assert(raw);
        cv::Mat image(120,160,CV_8UC1);unsigned n=0;
        while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
            image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);if(mirror)cv::flip(image,image,1);
            ++n;const auto result=negative.update(image,config,H,inverse,n,1+std::llround((n-1)*1000./30),25);
            if(result.ring.active())std::cerr<<"negative file="<<argv[file]<<" mirror="<<mirror<<" frame="<<n
                <<" side="<<int(result.ring.ring.status.side)<<" stage="<<int(result.ring.ring.status.stage)<<'\n';
            assert(!result.ring.active());
        }
        std::cout<<"negative "<<n<<" frames mirror="<<mirror<<" passed\n";
    }
    std::cout<<"PASS captured normal approach: rounded A, incoming bend, main/debug and cross negatives\n";
}
