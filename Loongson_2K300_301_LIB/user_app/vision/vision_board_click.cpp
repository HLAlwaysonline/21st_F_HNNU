#include "vision_board_click.hpp"
#include "board_config.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <sstream>
namespace vision {
BoardClickSnapshot capture_board_click(const cv::Mat& image,const cv::Mat& H,const cv::Mat& inverse,
    std::uint64_t frame,std::uint64_t epoch,int near_row) {
    BoardClickSnapshot s;
    if(near_row<26 || near_row>118 || image.type()!=CV_8UC1 || image.size()!=cv::Size(160,120) || H.size()!=cv::Size(3,3) ||
        H.type()!=CV_64FC1 || inverse.size()!=H.size() || inverse.type()!=H.type() ||
        !cv::checkRange(H) || !cv::checkRange(inverse))return s;
    // 与实时IPM窗口同一地面朝向；增大点选图而不改变物理比例。
    std::vector<cv::Point2f> ground{{79.5f,42.f},{79.5f,float(near_row)}};
    double d[2];for(int i=0;i<2;++i)d[i]=H.at<double>(2,0)*ground[i].x+H.at<double>(2,1)*ground[i].y+H.at<double>(2,2);
    if(!std::isfinite(d[0]) || !std::isfinite(d[1]) || d[0]*d[1]<=0)return s;
    cv::perspectiveTransform(ground,ground,H);
    const double length=ground[1].y-ground[0].y;
    if(!std::isfinite(length) || length<100 || length>20000)return s;
    s.mm_per_pixel=length/399;s.origin_x=ground[1].x-199.5*s.mm_per_pixel;s.origin_y=ground[0].y;
    const double scale=1/s.mm_per_pixel;
    const cv::Mat viewport=(cv::Mat_<double>(3,3)<<scale,0,-s.origin_x*scale,0,scale,-s.origin_y*scale,0,0,1);
    cv::warpPerspective(image,s.bird,viewport*H,{400,400},cv::INTER_NEAREST,cv::BORDER_CONSTANT,{0});
    s.binary=image.clone();s.H=H.clone();s.inverse=inverse.clone();s.id=frame;s.motion_epoch=epoch;s.near_row=near_row;
    return s;
}
std::string board_click_json(const BoardClickSnapshot& s) {
    if(!s.id)return "{}";
    std::vector<unsigned char> bits(400*400/8,0);
    for(int y=0;y<400;++y)for(int x=0;x<400;++x)
        if(s.bird.at<unsigned char>(y,x))bits[(y*400+x)/8]|=1u<<(7-x%8);
    static const char hex[]="0123456789abcdef";std::string encoded;encoded.reserve(bits.size()*2);
    for(auto b:bits) {encoded+=hex[b>>4];encoded+=hex[b&15];}
    std::ostringstream o;o<<"{\"id\":"<<s.id<<",\"motion_epoch\":"<<s.motion_epoch
        <<",\"width\":400,\"height\":400,\"mm_per_pixel\":"<<s.mm_per_pixel
        <<",\"near_row\":"<<s.near_row<<",\"p0_forward_mm\":"<<board::kBoardP0AxleForwardMm<<",\"bits_hex\":\""<<encoded<<"\"}";return o.str();
}
const char* calibrate_board_click(const BoardClickSnapshot& s,const std::array<cv::Point2f,4>& pixels,
    bool right,std::uint64_t token,cruise::BoardRouteCommand& output) {
    output={};if(!s.id || s.binary.empty() || !token || !std::isfinite(s.mm_per_pixel) || s.mm_per_pixel<=0)return "capture_required";
    std::vector<cv::Point2f> ground,image;
    for(const auto& p:pixels) {
        if(!std::isfinite(p.x) || !std::isfinite(p.y) || p.x<0 || p.x>399 || p.y<0 || p.y>399)return "click_range";
        ground.emplace_back(s.origin_x+p.x*s.mm_per_pixel,s.origin_y+p.y*s.mm_per_pixel);
    }
    cv::perspectiveTransform(ground,image,s.inverse);
    for(const auto& p:image)if(!std::isfinite(p.x) || !std::isfinite(p.y) || p.x<1 || p.x>158 || p.y<24.99 || p.y>s.near_row+.01)return "click_outside_camera";
    for(int i:{0,3})if(s.binary.at<unsigned char>(cvRound(image[i].y),cvRound(image[i].x))!=255)return "endpoint_must_be_white";
    cruise::BoardRouteCommand r;r.valid=true;r.token=token;
    for(int i=0;i<4;++i) {
        r.points[i]={ground[i].x-ground[0].x,board::kBoardP0AxleForwardMm-(ground[i].y-ground[0].y)};
        if(i && r.points[i].y<=r.points[i-1].y+10)return "click_order";
    }
    std::vector<cv::Point2f> edge{{10,float(s.near_row)},{149,float(s.near_row)}};
    cv::perspectiveTransform(edge,edge,s.H);
    if(!std::isfinite(edge[0].x) || !std::isfinite(edge[1].x) || std::abs(edge[1].x-edge[0].x)<1)return "arrival_line_invalid";
    const double ex=edge[0].x-ground[0].x,ey=board::kBoardP0AxleForwardMm-(edge[0].y-ground[0].y);
    r.arrival_slope=-(edge[1].y-edge[0].y)/(edge[1].x-edge[0].x);
    r.arrival_forward_mm=ey-r.arrival_slope*ex;
    const double side=right?1:-1;
    if(r.points[1].x*side<20 || r.points[2].x*side<20)return "click_direction";
    // P3处独立测道路局部切线，弯道不能直接拿起始车头方向当回正角。
    std::vector<cv::Point2f> tangent;
    for(int y:{cvRound(image[3].y)+3,cvRound(image[3].y)-3}) {
        if(y<25 || y>s.near_row)return "end_tangent_missing";
        int x=cvRound(image[3].x);if(s.binary.at<unsigned char>(y,x)!=255)return "end_tangent_missing";
        int l=x,rr=x;while(l>0 && s.binary.at<unsigned char>(y,l-1)==255)--l;
        while(rr<159 && s.binary.at<unsigned char>(y,rr+1)==255)++rr;
        if(l==0 || rr==159 || rr-l<6)return "end_tangent_missing";
        tangent.emplace_back((l+rr)*.5f,y);
    }
    cv::perspectiveTransform(tangent,tangent,s.H);
    const auto d=tangent[1]-tangent[0];
    if(!std::isfinite(d.x) || !std::isfinite(d.y) || d.y>=-1)return "end_tangent_missing";
    r.final_heading_deg=std::atan2(d.x,-d.y)*180/3.14159265358979323846;
    if(!cruise::valid_board_route(r))return "route_geometry";
    output=r;return nullptr;
}
}
