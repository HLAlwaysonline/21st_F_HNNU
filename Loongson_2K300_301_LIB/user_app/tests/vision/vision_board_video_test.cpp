#include "vision_main_path.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

// 同一真实录像的下方底座标注；前20帧仅1～4像素，单独列为不可可靠识别。
int main(int argc,char** argv) {
    using namespace vision;
    assert(argc==3);std::ifstream raw(argv[1],std::ios::binary),labels(argv[2]);assert(raw && labels);
    BoardBaseTracker tracker[2];std::uint64_t id[2]={};unsigned positives=0,stable=0;
    for(unsigned n=1;n<=289;++n) {
        cv::Mat image(120,160,CV_8UC1);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
        unsigned number;int valid,x,y,w,h;labels>>number>>valid>>x>>y>>w>>h;assert(labels && number==n);
        image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);const auto saved=image.clone();
        for(int mirror=0;mirror<2;++mirror) {
            cv::Mat input;if(mirror)cv::flip(image,input,1);else input=image;
            const auto start=find_start_line(input,27,6);
            const auto track=tracker[mirror].update(input,start,n,1+std::llround((n-1)*1000/9.766),25);
            if(!valid) {assert(!track.observed);continue;}
            const cv::Rect expected(mirror?160-x-w:x,y,w,h);
            if(!track.observed || track.current.box!=expected) {
                std::cerr<<"FAIL F"<<n<<" mirror="<<mirror<<" expected="<<expected
                    <<" actual="<<track.current.box<<" reason="<<track.reason<<'\n';
                return 1;
            }
            if(!id[mirror])id[mirror]=track.id;
            assert(track.id==id[mirror]);++positives;
            if(n>=23) {assert(track.confirmed);++stable;}
        }
        assert(cv::norm(saved,image,cv::NORM_INF)==0);
    }
    assert(positives==538 && stable==534);
    std::cout<<"PASS real base F21..289 and mirror: 538 current boxes, stable ID, 534 confirmed; F1..20 unresolved rejected\n";
}
