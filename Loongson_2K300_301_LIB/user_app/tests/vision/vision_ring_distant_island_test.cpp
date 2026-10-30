#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==3);
    const auto config=camera_debug_config();
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    for(int frame:{21,22,23,24,25,26})for(bool mirror:{false,true}) {
        std::ifstream raw(argv[1],std::ios::binary);assert(raw);raw.seekg((frame-1)*19200);
        cv::Mat image(120,160,CV_8UC1);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
        if(mirror)cv::flip(image,image,1);
        const auto saved=image.clone();MainPathProcessor main;RingDebugProcessor debug;
        for(unsigned i=0;i<13;++i) {
            const auto m=main.update(image,config,H,inverse,i+1,1+i*11,25);
            const auto d=debug.update(image,config,{},H,inverse,i+1,1+i*11,25);
            if(i>=8) {
                if(m.ring.ring.status.stage!=RingPatchStage::Discover)
                    std::cerr<<"frame="<<frame<<" mirror="<<mirror<<" main="<<int(m.ring.ring.status.stage)
                        <<" debug="<<int(d.result.ring.status.stage)<<" cross="<<cross_phase_name(m.cross.phase)<<'\n';
                assert(m.ring.ring.status.stage==RingPatchStage::Discover);
                assert(m.ring.ring.status.side==(mirror?RingSide::Left:RingSide::Right));
                assert(m.ring.ring.status.stage==d.result.ring.status.stage);
                assert(m.ring.ring.features.p.x<0 && m.ring.ring.patch.points.empty());
                assert(m.ring.guidance.result.valid && m.ring.guidance.result.target_y==55);
                assert(!m.ring.guidance.result.ring_debug);
            }
        }
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        // 相同A/弯道去掉当前封闭黑岛后，不能继续判环。
        cv::Mat labels,stats,centers;
        const int count=cv::connectedComponentsWithStats(image==0,labels,stats,centers);
        cv::Mat island_mask=cv::Mat::zeros(image.size(),CV_8UC1);
        for(int i=1;i<count;++i) {
            const int x=stats.at<int>(i,cv::CC_STAT_LEFT),y=stats.at<int>(i,cv::CC_STAT_TOP),
                w=stats.at<int>(i,cv::CC_STAT_WIDTH),h=stats.at<int>(i,cv::CC_STAT_HEIGHT);
            if(x>0 && x+w<160 && y>25 && y+h<93)island_mask.setTo(255,labels==i);
        }
        image.setTo(255,island_mask);
        MainPathProcessor ordinary;
        for(unsigned i=0;i<13;++i)assert(!ordinary.update(image,config,H,inverse,i+1,1+i*11,25).ring.active());
        // 黑岛厚度/宽度调参仍然实际参与发现；未知像素不能充当封闭支持。
        for(int check=0;check<3;++check) {
            RingPatchTuning tuning;auto invalid=saved.clone();
            if(check==0)tuning.p_prominence=80;
            if(check==1)tuning.island_width=120;
            if(check==2)invalid.setTo(kRoadInvalid,island_mask);
            MainPathProcessor rejected;
            for(unsigned i=0;i<13;++i)
                assert(!rejected.update(invalid,config,H,inverse,i+1,1+i*11,25,tuning).ring.active());
        }
    }
    for(bool mirror:{false,true}) {
        MainPathProcessor main;std::ifstream raw(argv[1],std::ios::binary);assert(raw);
        cv::Mat image(120,160,CV_8UC1);unsigned n=0,first=0;bool ap=false,entry=false;
        auto previous_cross=CrossPhase::Normal;
        while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
            if(mirror)cv::flip(image,image,1);
            ++n;const auto m=main.update(image,config,H,inverse,n,1+std::llround((n-1)*1000./10.743),25);
            if(previous_cross!=CrossPhase::Normal)assert(!m.ring.active());
            previous_cross=m.cross.phase;
            const auto stage=m.ring.ring.status.stage;
            if(m.ring.active()) {
                if(!first)first=n;
                assert(m.ring.ring.status.side==(mirror?RingSide::Left:RingSide::Right));
            }
            ap=ap || stage==RingPatchStage::FirstSeen;
            entry=entry || stage==RingPatchStage::InitialEntry;
            if(stage==RingPatchStage::InitialEntry) {
                assert(m.ring.guidance.result.valid);
                assert(m.ring.guidance.result.target_y>=55 && m.ring.guidance.result.target_y<=80);
                assert(m.ring.selected_route==(mirror?RingRoute::Left:RingRoute::Right));
            }
        }
        assert(n==114 && first>0 && first<=26 && ap && entry);
    }
    for(bool mirror:{false,true}) {
        MainPathProcessor main;std::ifstream raw(argv[2],std::ios::binary);assert(raw);
        cv::Mat image(120,160,CV_8UC1);unsigned n=0;
        while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
            image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
            if(mirror)cv::flip(image,image,1);
            ++n;const auto m=main.update(image,config,H,inverse,n,1+std::llround((n-1)*1000./30),25);
            if(n>=600 && n<=640)assert(!m.ring.active());
        }
        assert(n==988);
    }
    std::cout<<"PASS: captured thin distant island, main/debug mirrors, no early P, missing/unknown and mixed-scene evidence\n";
}
