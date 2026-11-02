#include "vision_board_plan.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <string>
namespace vision {
bool valid_board_plan_tuning(const BoardPlanTuning& t) {
    return t.angle_deg>=5 && t.angle_deg<=75 && t.out_cm>=5 && t.out_cm<=150 &&
        t.pass_cm>=5 && t.pass_cm<=200 && t.return_cm>=5 && t.return_cm<=150;
}
BoardFourPointPlan make_board_four_point_plan(BoardDirection direction,const BoardPlanTuning& t) {
    BoardFourPointPlan p;
    if(!valid_board_plan_tuning(t) || (direction!=BoardDirection::Left && direction!=BoardDirection::Right)) {
        p.reason="BAD_PLAN_INPUT";return p;
    }
    const float a=t.angle_deg*static_cast<float>(CV_PI)/180;
    const float side=direction==BoardDirection::Left?-1.f:1.f;
    const cv::Point2f out{side*10*t.out_cm*std::sin(a),10*t.out_cm*std::cos(a)};
    const cv::Point2f back{-side*10*t.return_cm*std::sin(a),10*t.return_cm*std::cos(a)};
    p.local[1]=out;p.local[2]=out+cv::Point2f{0,10.f*t.pass_cm};p.local[3]=p.local[2]+back;
    p.generated=true;
    p.reason=t.out_cm==t.return_cm?"PLAN_LOCAL_TANGENT_ONLY":"PLAN_END_OFFSET";
    return p;
}
namespace {
bool project(const cv::Mat& H,cv::Point2f p,cv::Point2f& q,double& w) {
    if(H.type()!=CV_64FC1 || H.rows!=3 || H.cols!=3 || !cv::checkRange(H))return false;
    w=H.at<double>(2,0)*p.x+H.at<double>(2,1)*p.y+H.at<double>(2,2);
    if(!std::isfinite(w) || std::abs(w)<1e-8)return false;
    q.x=static_cast<float>((H.at<double>(0,0)*p.x+H.at<double>(0,1)*p.y+H.at<double>(0,2))/w);
    q.y=static_cast<float>((H.at<double>(1,0)*p.x+H.at<double>(1,1)*p.y+H.at<double>(1,2))/w);
    return std::isfinite(q.x) && std::isfinite(q.y) && std::abs(q.x)<1e6 && std::abs(q.y)<1e6;
}
}
void project_board_four_point_plan(BoardFourPointPlan& p,cv::Point2f origin,cv::Point2f forward,
    const cv::Mat& H,const cv::Mat& inverse) {
    p.projected=false;p.visible={};
    if(!p.generated)return;
    cv::Point2f o,f,r;double wo,wf,wr;
    if(!project(H,origin,o,wo) || !project(H,forward,f,wf) || !project(H,origin+cv::Point2f{1,0},r,wr) ||
        wo*wf<=0 || wo*wr<=0 || cv::norm(f-o)<1) {p.reason="PLAN_NO_GROUND_REFERENCE";return;}
    f-=o;f*=1.f/static_cast<float>(cv::norm(f));
    cv::Point2f right{-f.y,f.x};if(right.dot(r-o)<0)right=-right;
    std::array<cv::Point2f,4> pixels{};double first_w=0;
    for(std::size_t i=0;i<4;++i) {
        double w;
        if(!project(inverse,o+right*p.local[i].x+f*p.local[i].y,pixels[i],w) ||
            (i && w*first_w<=0)) {p.reason="PLAN_PROJECTION_UNAVAILABLE";return;}
        if(!i)first_w=w;
    }
    p.image=pixels;p.projected=true;
    for(std::size_t i=0;i<4;++i)p.visible[i]=pixels[i].x>=0 && pixels[i].x<160 && pixels[i].y>=25 && pixels[i].y<=89;
}
void draw_board_four_point_plan(cv::Mat& image,const BoardFourPointPlan& p) {
    if(!p.generated || !p.projected)return;
    const cv::Rect roi(0,25,160,65);
    for(int i=1;i<4;++i) {
        cv::Point a=p.image[i-1],b=p.image[i];
        if(cv::clipLine(roi,a,b))cv::line(image,a,b,{255,0,255},1);
    }
    for(int i=0;i<4;++i)if(p.visible[i]) {
        cv::circle(image,p.image[i],2,{255,0,255},-1);
        cv::putText(image,"P"+std::to_string(i),p.image[i]+cv::Point2f{2,-2},cv::FONT_HERSHEY_SIMPLEX,.25,{255,0,255});
    }
}
}
