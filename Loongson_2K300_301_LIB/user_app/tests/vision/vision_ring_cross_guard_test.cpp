#include "vision_main_path.hpp"
#include "vision_ring_debug.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    using namespace vision;assert(argc==4);
    const auto config=camera_debug_config();
    const auto H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},
        {92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::Mat inverse;assert(cv::invert(H,inverse));
    for(int file=1;file<=2;++file)for(bool mirror:{false,true}) {
        std::ifstream raw(argv[file],std::ios::binary);assert(raw);
        cv::Mat image(120,160,CV_8UC1);unsigned n=0;
        while(raw.read(reinterpret_cast<char*>(image.data),19200)) {
            ++n;image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
            if(mirror)cv::flip(image,image,1);
            // 每帧均从普通状态启动，避免顺序回放已有十字状态掩盖错误环岛候选。
            MainPathProcessor main;RingDebugProcessor debug;
            for(unsigned i=0;i<13;++i) {
                const auto m=main.update(image,config,H,inverse,i+1,1+i*11,25);
                const auto d=debug.update(image,config,{},H,inverse,i+1,1+i*11,25);
                if(m.ring.active() || d.result.active())
                    std::cerr<<"file="<<file<<" frame="<<n<<" mirror="<<mirror
                        <<" main="<<int(m.ring.ring.status.stage)<<" debug="<<int(d.result.ring.status.stage)<<'\n';
                assert(!m.ring.active() && !d.result.active());
            }
        }
        assert(n==(file==1?162u:1196u));
    }
    // 远端另一侧角点不能否决近端真实入口，保留此前被过宽双侧规则损失的角度。
    for(int frame:{92,104})for(bool mirror:{false,true}) {
        std::ifstream raw(argv[3],std::ios::binary);assert(raw);raw.seekg((frame-1)*19200);
        cv::Mat image(120,160,CV_8UC1);raw.read(reinterpret_cast<char*>(image.data),19200);assert(raw);
        if(mirror)cv::flip(image,image,1);
        MainPathProcessor main;RingDebugProcessor debug;
        for(unsigned i=0;i<13;++i) {
            const auto m=main.update(image,config,H,inverse,i+1,1+i*11,25);
            const auto d=debug.update(image,config,{},H,inverse,i+1,1+i*11,25);
            if(i>=8) {
                const auto expected=mirror?RingSide::Left:RingSide::Right;
                assert(m.ring.active() && m.ring.ring.status.side==expected);
                assert(d.result.active() && d.result.ring.status.side==expected);
            }
        }
    }
    std::cout<<"PASS: independent cross/ordinary poses and mirrors do not acquire ring ownership\n";
}
