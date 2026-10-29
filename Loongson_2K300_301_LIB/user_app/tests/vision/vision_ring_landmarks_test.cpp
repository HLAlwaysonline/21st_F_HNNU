#include "vision_ring_patch.hpp"
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <cassert>
#include <iostream>

int main(int argc,char** argv)
{
    using namespace vision;
    // 真实0/255录像；F118标A/P，F147标入环V，F216标外轮廓V几何候选，手绘容差2像素。
    // 单帧几何候选不证明后半环内/外V身份；身份仍须状态序列确认。
    assert(argc==2);
    std::ifstream input(argv[1],std::ios::binary);
    assert(input);
    int count=0;
    for (int frame=1;;++frame)
    {
        cv::Mat binary(120,160,CV_8UC1);
        input.read(reinterpret_cast<char*>(binary.data),19200);
        if (!input) break;
        const auto saved=binary.clone();
        const auto start=find_start_line(binary,27,6);
        BorderTrace l,r;trace_borders(binary,start,l,r,25);
        const auto original_left=l.points, original_right=r.points;
        const auto found=locate_ring_landmarks(binary,start,l,r,RingSide::Left,25);
        const auto close=[](cv::Point p,cv::Point expected) {
            return std::abs(p.x-expected.x)<=2 && std::abs(p.y-expected.y)<=2;
        };
        if (frame==118)
        {
            assert(close(found.a,{47,69}) && close(found.p,{67,39}));
            assert(found.entry_v==cv::Point(-1,-1)); // 平滑外侧斜坡不是入环V。
            const auto ap=locate_ring_ap(binary,start,l,r,RingSide::Left,25);
            assert(ap.features.p==found.p); // 真实回归：旧实现选错外部黑支路(73,30)。
            auto unknown=binary.clone();unknown.at<unsigned char>(39,50)=kRoadInvalid;
            assert(locate_ring_landmarks(unknown,start,l,r,RingSide::Left,25).p==cv::Point(-1,-1));
        }
        if (frame==147) assert(close(found.entry_v,{72,44}) && found.p==cv::Point(-1,-1));
        if (frame==216) assert(close(found.outer_v,{77,55}));
        assert(!found.a_held && !found.p_held);
        for (const auto p:{found.a,found.p,found.entry_v,found.inner_v,found.outer_v})
            assert(p==cv::Point(-1,-1) || (p.x>=0 && p.x<160 && p.y>=25 && p.y<=92 &&
                binary.at<unsigned char>(p)==kRoadWhite));
        cv::Mat mirror;cv::flip(binary,mirror,1);
        auto ms=start;ms.left_x=159-start.right_x;ms.right_x=159-start.left_x;
        // 隔离定位模块的镜像性质；双边相遇时，底层先左后右可能少一末端采样。
        auto ml=r,mr=l;
        for (auto* border:{&ml,&mr}) for (auto& p:border->points) p.x=159-p.x;
        if (frame==118 || frame==147 || frame==216) trace_borders(mirror,ms,ml,mr,25);
        const auto reflected=locate_ring_landmarks(mirror,ms,ml,mr,RingSide::Right,25);
        const auto flip=[](cv::Point p) { return p.x<0?p:cv::Point(159-p.x,p.y); };
        if (flip(found.a)!=reflected.a || flip(found.p)!=reflected.p ||
            flip(found.entry_v)!=reflected.entry_v || flip(found.inner_v)!=reflected.inner_v ||
            flip(found.outer_v)!=reflected.outer_v)
            std::cerr<<"Mirror F"<<frame<<" seeds "<<start.left_x<<','<<start.right_x<<" vs "<<ms.left_x<<','<<ms.right_x
                <<" original "<<found.a<<found.p<<found.entry_v<<found.inner_v<<found.outer_v
                <<" reflected "<<reflected.a<<reflected.p<<reflected.entry_v<<reflected.inner_v<<reflected.outer_v<<std::endl;
        assert(flip(found.a)==reflected.a && flip(found.p)==reflected.p &&
            flip(found.entry_v)==reflected.entry_v && flip(found.inner_v)==reflected.inner_v &&
            flip(found.outer_v)==reflected.outer_v);
        assert(cv::norm(binary,saved,cv::NORM_INF)==0 && l.points==original_left && r.points==original_right);
        assert(locate_ring_landmarks(binary,start,l,r,RingSide::None,25).p==cv::Point(-1,-1));
        ++count;
    }
    assert(count==526);
    cv::Mat black(120,160,CV_8UC1,cv::Scalar(0));
    const auto none=locate_ring_landmarks(black,{}, {},{},RingSide::Left,25);
    assert(none.a==cv::Point(-1,-1) && none.p==cv::Point(-1,-1) &&
        none.entry_v==cv::Point(-1,-1) && none.inner_v==cv::Point(-1,-1) && none.outer_v==cv::Point(-1,-1));
    std::cout<<"PASS: 3 human-labelled geometric frames, independent entry V, 526 mirror invariants, immutable inputs; no later-ring identity claim\n";
}
