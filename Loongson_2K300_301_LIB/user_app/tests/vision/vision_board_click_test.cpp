#include "vision_board_click.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <iostream>
int main() {
    using namespace vision;
    cv::Mat binary(120,160,CV_8UC1,cv::Scalar(0));binary(cv::Rect(60,25,40,68)).setTo(255);
    const cv::Mat H=(cv::Mat_<double>(3,3)<<10,0,-800,0,10,0,0,0,1);cv::Mat inverse;cv::invert(H,inverse);
    const auto s=capture_board_click(binary,H,inverse,1,2);assert(s.id==1 && s.motion_epoch==2 && s.bird.size()==cv::Size(400,400));
    auto pixel=[&](float x,float y) {return cv::Point2f((x*10-800-s.origin_x)/s.mm_per_pixel,(y*10-s.origin_y)/s.mm_per_pixel);};
    std::array<cv::Point2f,4> points{{pixel(80,88),pixel(57,75),pixel(57,58),pixel(80,49)}};
    cruise::BoardRouteCommand route;
    assert(!calibrate_board_click(s,points,false,3,route));
    assert(route.valid && route.points[0].x==0 && route.points[0].y==270);
    assert(std::abs(route.points[1].x+230)<.01 && std::abs(route.points[3].y-660)<.01);
    assert(std::abs(route.final_heading_deg)<.001);
    assert(std::abs(route.arrival_forward_mm-230)<.01 && std::abs(route.arrival_slope)<.001);
    auto bottom=points;bottom[0]=pixel(80,92);
    assert(!calibrate_board_click(s,bottom,false,4,route)); // 下沿最后一个像素可直接选P0。
    assert(std::abs(route.arrival_forward_mm-270)<.01);
    cruise::BoardRouteFollower follower;assert(follower.update(route,.005,0,0,0,.3,75).target==1);
    // 改变裁切范围，必须按当前ROI的下沿换算，不拿原图119行或固定92行代替。
    const auto shorter=capture_board_click(binary,H,inverse,2,2,90);
    auto short_points=points;
    for(int i=0;i<4;++i)short_points[i]=cv::Point2f((s.origin_x+points[i].x*s.mm_per_pixel-shorter.origin_x)/shorter.mm_per_pixel,
        (s.origin_y+points[i].y*s.mm_per_pixel-shorter.origin_y)/shorter.mm_per_pixel);
    assert(!calibrate_board_click(shorter,short_points,false,5,route));
    assert(std::abs(route.arrival_forward_mm-250)<.01);
    assert(binary.at<unsigned char>(75,57)==0); // 中间点处黑地允许，端点仍回白地。
    assert(calibrate_board_click(s,points,true,3,route));assert(!route.valid);
    auto bad=points;bad[3]=pixel(57,49);assert(calibrate_board_click(s,bad,false,3,route));
    bad=points;std::swap(bad[1],bad[2]);assert(calibrate_board_click(s,bad,false,3,route));
    bad=points;bad[1].x=-1;assert(calibrate_board_click(s,bad,false,3,route));
    assert(board_click_json(s).find("\"p0_forward_mm\":270")!=std::string::npos);
    assert(!capture_board_click({},H,inverse,1,2).id);
    std::cout<<"PASS frozen IPM geometry, 270mm axle transform, selected black legs, endpoint white and sequence/direction gates\n";
}
