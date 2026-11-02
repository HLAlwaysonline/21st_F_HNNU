#include "vision_board_live.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
int main(int argc,char** argv) {
    using namespace vision;
    const auto left=make_board_four_point_plan(BoardDirection::Left,{});
    const auto right=make_board_four_point_plan(BoardDirection::Right,{});
    assert(left.generated && right.generated);
    for(int i=0;i<4;++i) {
        assert(std::abs(left.local[i].x+right.local[i].x)<.001);
        assert(std::abs(left.local[i].y-right.local[i].y)<.001);
    }
    for(int i=1;i<4;++i)assert(std::abs(cv::norm(left.local[i]-left.local[i-1])-(i==2?300:200))<.001);
    assert(std::abs(left.local[1].x+141.421356)<.001 && std::abs(left.local[3].x)<.001);
    assert(std::abs(left.local[3].y-582.842712)<.001);
    BoardPlanTuning t;t.angle_deg=0;assert(!make_board_four_point_plan(BoardDirection::Left,t).generated);
    assert(!make_board_four_point_plan(BoardDirection::Unknown,{}).generated);
    t={};t.return_cm=25;assert(std::string(make_board_four_point_plan(BoardDirection::Left,t).reason)=="PLAN_END_OFFSET");
    auto p=left;const cv::Mat H=(cv::Mat_<double>(3,3)<<10,0,0,0,10,0,0,0,1);cv::Mat inverse;cv::invert(H,inverse);
    project_board_four_point_plan(p,{80,89},{80,75},H,inverse);
    assert(p.projected && p.visible[0] && cv::norm(p.image[0]-cv::Point2f(80,89))<.001);
    assert(p.image[1].x<80 && p.image[1].y<89);
    auto rotated=left;project_board_four_point_plan(rotated,{80,89},{90,79},H,inverse);
    assert(rotated.projected && cv::norm(rotated.image[3]-p.image[3])>5);
    auto missing=left;project_board_four_point_plan(missing,{80,89},{80,75},{},{});assert(!missing.projected);
    auto outside=left;const cv::Mat I=cv::Mat::eye(3,3,CV_64F);
    project_board_four_point_plan(outside,{80,89},{80,75},I,I);
    assert(outside.projected && !outside.visible[1] && outside.image[1].x<0); // 不夹到画面边缘。
    assert(argc==2);std::ifstream input(argv[1],std::ios::binary);assert(input);
    const auto real_H=make_ground_homography({{67.245f,62.945f},{88.815f,62.285f},{92.115f,74.235f},{64.70f,75.575f}},200,125,{160,120});
    cv::invert(real_H,inverse);BoardLiveTuning tuning;tuning.plan_mode=1;tuning.vehicle_width_mm=190;
    BoardLiveProcessor engine,click_engine;int generated=0,before_near=0,count=0,captures=0;
    auto click=tuning;click.plan_mode=2;cruise::MotorState stopped;stopped.yaw_valid=true;stopped.control_age_ms=0;stopped.motion_age_ms=200;
    stopped.left_mps=cruise::wheel_speed_mps(1,512,-1);stopped.right_mps=cruise::wheel_speed_mps(-1,512,1);
    stopped.left_position_mm=100.9;stopped.right_position_mm=-42.1;stopped.gyro_motion_epoch=5;
    for(;;) {
        cv::Mat image(120,160,CV_8UC1);input.read(reinterpret_cast<char*>(image.data),19200);if(!input)break;
        ++count;image.rowRange(0,25).setTo(0);image.rowRange(93,120).setTo(0);
        const auto f=engine.update(image,camera_debug_config(),tuning,real_H,inverse,count,1+std::llround((count-1)*1000/9.79),25);
        assert(!f.path.result.valid); // 几何预览不伪装控制路线。
        if(f.plan.generated) {
            ++generated;assert(f.state.base.observed && f.state.base.confirmed);
            assert(f.state.base.current.box.br().y-1>=tuning.stages.near_y);
            assert(cv::norm(f.plan.local[3]-left.local[3])<.001);
        } else if(f.state.base.observed && f.state.base.current.box.br().y-1<tuning.stages.near_y)++before_near;
        const auto frozen=click_engine.update(image,camera_debug_config(),click,real_H,inverse,count,1+std::llround((count-1)*1000/9.79),25,stopped,true);
        assert(!frozen.path.result.valid); // 冻结本身不生成可启动命令。
        if(frozen.capture.id) {
            ++captures;assert(frozen.state.base.observed && frozen.state.base.confirmed);
            assert(frozen.capture.left_position_mm==stopped.left_position_mm && frozen.capture.right_position_mm==stopped.right_position_mm);
            assert(frozen.capture.gyro_motion_epoch==5);
            assert(frozen.state.base.current.box.br().y-1>=click.stages.near_y);
            auto moving=stopped;moving.motion_age_ms=0;moving.left_mps=.1;
            auto refused=click_engine;
            assert(!refused.update(image,camera_debug_config(),click,real_H,inverse,count+1,6+std::llround((count-1)*1000/9.79),25,moving,true).capture.id);
        }
        const auto json=board_live_json(f);assert(json.find("\"plan\":{")!=std::string::npos);
    }
    assert(count==117 && generated>0 && before_near>0 && captures>0);
    click.route.valid=true;click.route.token=1;click.route.arrival_forward_mm=270;click.route.points={{{0,270},{-140,410},{-140,710},{0,850}}};
    cv::Mat black(120,160,CV_8UC1,cv::Scalar(0));BoardLiveProcessor scoped;
    const auto crossing=scoped.update(black,camera_debug_config(),click,real_H,inverse,200,10000,25);
    assert(crossing.path.result.valid && crossing.path.result.source==PathSource::BoardRoute);
    click.plan_mode=0;assert(!scoped.update(black,camera_debug_config(),click,real_H,inverse,201,10005,25).path.result.valid);
    std::cout<<"PASS 45deg/200-300-200mm, mirrored/rotated/projection/invalid geometry; real replay triggered "<<generated<<"/117 frames; preview never drives\n";
}
