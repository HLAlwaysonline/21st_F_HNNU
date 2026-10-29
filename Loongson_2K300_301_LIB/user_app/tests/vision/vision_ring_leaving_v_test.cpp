#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

namespace {
vision::RingPatchMachine leaving() {
    vision::RingPatchMachine machine;assert(machine.start(vision::RingSide::Left));
    for(unsigned stage=2;stage<=6;++stage)assert(machine.advance(static_cast<vision::RingPatchStage>(stage)));
    return machine;
}
void views(const cv::Mat& raw) {
    using namespace vision;
    // 手工核对的截图V=(57,49)；仿射视角仅检查像素敏感性，不替代板端多角度验收。
    for(const int sampling:{cv::INTER_NEAREST,cv::INTER_LINEAR})for(int angle=-15;angle<=15;angle+=5) {
        const auto warp=cv::getRotationMatrix2D({80,89},angle,1);
        std::vector<cv::Point2f> projected;cv::transform(std::vector<cv::Point2f>{{57,49}},projected,warp);
        cv::Mat image;cv::warpAffine(raw,image,warp,raw.size(),sampling,cv::BORDER_CONSTANT,cv::Scalar(0));
        cv::threshold(image,image,128,255,cv::THRESH_BINARY);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto saved=image.clone();const auto seed=find_start_line(image,27,6);BorderTrace l,r;
        trace_borders(image,seed,l,r,25);auto machine=leaving();
        const auto frame=machine.update(image,seed,l,r,1,25);
        const auto v=frame.features.outer_v;
        if(v.x<0 || cv::norm(cv::Point2f(v)-projected.front())>3)
            std::cerr<<"view sampling="<<sampling<<" angle="<<angle<<" V="<<v<<" projected="<<projected.front()<<'\n';
        assert(v.x>=0 && cv::norm(cv::Point2f(v)-projected.front())<=3);
        assert(frame.patch.reason==RingPatchReason::Ready);
        assert(frame.patch.points.front()==cv::Point2f(seed.left_x,seed.y));
        assert(frame.patch.points.back()==cv::Point2f(v));
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
    }
}
}
int main(int argc,char** argv) {
    using namespace vision;
    assert(argc==2);
    const StartLine start{true,92,20,112};
    RingPatchFeatures point;point.outer_v={57,49};point.p={62,40};
    const auto patch=make_ring_patch({RingPatchStage::Leaving,RingSide::Left},point,start,{160,120},25);
    assert(patch.reason==RingPatchReason::Ready);
    if(patch.points.front()!=cv::Point2f(20,92))
        std::cerr<<"stage6 must start at current left seed, got "<<patch.points.front()<<'\n';
    assert(patch.points.front()==cv::Point2f(20,92) && patch.points.back()==cv::Point2f(57,49));
    std::ifstream input(argv[1],std::ios::binary);assert(input);
    auto machine=leaving();unsigned patches=0,last_patch=0,ended=0;
    for(unsigned n=337;n<=456;++n) {
        cv::Mat image(120,160,CV_8UC1);input.seekg((n-1)*19200);
        input.read(reinterpret_cast<char*>(image.data),19200);assert(input);
        if(n==388)views(image);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto saved=image.clone();
        const auto seed=find_start_line(image,27,6);BorderTrace l,r;trace_borders(image,seed,l,r,25);
        const auto f=machine.update(image,seed,l,r,1+std::llround((n-337)*1000./30),25);
        assert(cv::norm(image,saved,cv::NORM_INF)==0);
        if(f.status.stage!=RingPatchStage::Leaving) {ended=n;break;}
        assert(f.features.p.x<0 && !f.features.p_held);
        if(n==388)assert(f.features.outer_v==cv::Point(57,49));
        if(f.patch.reason!=RingPatchReason::Ready)continue;
        ++patches;last_patch=n;
        assert(f.patch.boundary==RingSide::Left);
        assert(f.patch.points.front()==cv::Point2f(seed.left_x,seed.y));
        assert(f.patch.points.back()==cv::Point2f(f.features.outer_v));
    }
    assert(patches==65 && last_patch==417 && ended==421);
    std::cout<<"PASS: stage6 current V to left seed, F353..417 continuous; exit421; 14 synthetic views; source unchanged\n";
}
