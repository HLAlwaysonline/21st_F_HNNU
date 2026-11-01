#include "vision_board.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace vision {
namespace {
constexpr std::uint64_t kConfirmMs=80,kLostMs=120,kGapMs=200;
bool input_ok(const cv::Mat& image,const StartLine& s,int top) {
    return !image.empty() && image.type()==CV_8UC1 && supported_image_size(image.size()) &&
        s.valid && top>=0 && top<s.y && s.y<image.rows &&
        s.left_x>=0 && s.left_x<=s.right_x && s.right_x<image.cols;
}
cv::Point2f midpoint(const cv::Rect& r) {
    return {r.x+(r.width-1)*0.5f,r.y+(r.height-1)*0.5f};
}
bool board_graphic_above(const cv::RotatedRect& base,
    const std::vector<std::vector<cv::Point>>& contours,const cv::Mat& black,float scale,int base_ink) {
    // 板面图案只作位置证据，不识别类别；沿法线判断，允许斜视时两个外接框交叠。
    cv::Point2f corners[4];base.points(corners);
    const auto a=corners[1]-corners[0],b=corners[2]-corners[1];
    auto along=cv::norm(a)>cv::norm(b)?a:b;
    const float length=static_cast<float>(cv::norm(along));
    if(length<1)return false;
    along*=1.0f/length;
    cv::Point2f up{-along.y,along.x};if(up.y>0)up=-up;
    const float half=std::min(base.size.width,base.size.height)*0.5f;
    // 零星两三个噪点不能给大黑岛提供“板面”证据；图案像素须与底座规模相称。
    const float required_ink=std::max(2*scale*scale,base_ink*0.20f);
    for(const auto& contour:contours) {
        const auto box=cv::boundingRect(contour);
        if(box.x<=0 || box.y<=0 || box.br().x>=black.cols || box.br().y>=black.rows ||
            box.area()<required_ink)continue;
        float lo_a=1e6f,hi_a=-1e6f,lo_n=1e6f,hi_n=-1e6f;
        for(const auto& p:contour) {
            const auto delta=cv::Point2f(p)-base.center;
            const float x=delta.dot(along),y=delta.dot(up);
            lo_a=std::min(lo_a,x);hi_a=std::max(hi_a,x);
            lo_n=std::min(lo_n,y);hi_n=std::max(hi_n,y);
        }
        const float gap=lo_n-half,longer=length+1;
        if(hi_a-lo_a>longer*1.5f || std::abs((lo_a+hi_a)*0.5f)>longer*0.7f ||
            gap<0.5f*scale || gap>std::max(4*scale,longer*0.8f) ||
            hi_n>std::max(8*scale,longer*1.5f))continue;
        if(cv::countNonZero(black(box))>=required_ink)return true;
    }
    return false;
}
}
std::vector<BoardBase> find_board_bases(const cv::Mat& binary,const StartLine& start,int top) {
    std::vector<BoardBase> bases;
    if(!input_ok(binary,start,top))return bases;
    const int bottom=std::min(start.y,image_y(kVehicleTopY,binary.rows)-1);
    if(bottom-top<5)return bases;
    const cv::Rect roi{0,top,binary.cols,bottom-top+1};
    // 只接受与起扫白段相通的白地面；Unknown和车体从不改白。
    cv::Mat road;
    cv::compare(binary(roi),kRoadWhite,road,cv::CMP_EQ);
    const int seed_x=(start.left_x+start.right_x)/2;
    int seed_y=bottom;
    while(seed_y>=top && road.at<uchar>(seed_y-top,seed_x)!=255)--seed_y;
    if(seed_y<top)return bases;
    cv::floodFill(road,{seed_x,seed_y-top},cv::Scalar(128),nullptr,{}, {},4);
    cv::Mat black;
    cv::compare(binary(roi),kRoadBlack,black,cv::CMP_EQ);
    std::vector<std::vector<cv::Point>> contours;
    // 白赛道通常是外侧黑背景的孔洞；RETR_EXTERNAL会连孔中的底座一并漏掉。
    cv::findContours(black,contours,cv::RETR_LIST,cv::CHAIN_APPROX_SIMPLE);
    const float scale=binary.cols/160.0f;
    for(const auto& contour:contours) {
        if(contour.size()<2)continue;
        const auto box=cv::boundingRect(contour);
        // 触ROI/画框的黑区不具备闭合底座证据，包括赛道外侧、裁切块和遮挡。
        if(box.x<=1 || box.y<=1 || box.br().x>=roi.width-1 || box.br().y>=roi.height-1)continue;
        const auto rectangle=cv::minAreaRect(contour);
        const float longer=std::max(rectangle.size.width,rectangle.size.height)+1;
        const float shorter=std::min(rectangle.size.width,rectangle.size.height)+1;
        if(longer<5*scale || longer>45*scale || shorter<scale || shorter>12*scale ||
            longer/shorter<2 || longer/shorter>12)continue;
        // 远处底座只有一行，斜视阶梯边缘的轮廓面积也不等于真实像素占比。
        // 用像素填充率，并沿长边法线核对分离的上方板面图案，避免把图案自身当底座。
        const int base_ink=cv::countNonZero(black(box));
        if(!board_graphic_above(rectangle,contours,black,scale,base_ink))continue;
        const int margin=std::max(1,cvRound(scale));
        const cv::Rect halo{box.x-margin,box.y-margin,box.width+2*margin,box.height+2*margin};
        if((halo & cv::Rect(0,0,roi.width,roi.height))!=halo)continue;
        int white=0,total=0,unknown=0;
        for(int y=halo.y;y<halo.br().y;++y)for(int x=halo.x;x<halo.br().x;++x) {
            if(box.contains({x,y}))continue;
            ++total;white+=road.at<uchar>(y,x)==128;
            const int p=binary.at<uchar>(y+top,x);
            unknown+=p!=kRoadBlack && p!=kRoadWhite;
        }
        if(unknown || white<total*0.8)continue;
        BoardBase base;
        base.box=box+cv::Point(0,top);
        base.rectangle=rectangle;base.rectangle.center.y+=top;
        base.black_fraction=std::min(1.0f,base_ink/(longer*shorter));
        // 两行厚的小底座偶有单个突出像素，轮廓矩形扩大后仍保留至少半数实测黑像素。
        if(base.black_fraction<0.50f)continue;
        bases.push_back(base);
    }
    std::sort(bases.begin(),bases.end(),[](const BoardBase& a,const BoardBase& b) {
        return a.box.br().y>b.box.br().y;
    });
    return bases;
}

BoardTrack BoardBaseTracker::update(const cv::Mat& image,const StartLine& start,
    std::uint64_t frame,std::uint64_t now,int top) {
    const bool stale=timed_ && (frame<=frame_ || now<=time_ || now-time_>kGapMs || size_!=image.size());
    if(stale) {
        track_={};hits_=0;timed_=false;
        // 断流后的当前帧仅重新开始确认，重复/倒序帧不参与确认。
        if(frame<=frame_ || now<=time_)return BoardTrack{{},{},0,false,false,"STALE_FRAME"};
    }
    timed_=true;frame_=frame;time_=now;size_=image.size();
    track_.observed=false;track_.current={};
    if(!input_ok(image,start,top)) {
        track_={};hits_=0;track_.reason="BAD_INPUT";return track_;
    }
    auto candidates=find_board_bases(image,start,top);
    const BoardBase* selected=nullptr;
    if(track_.id) {
        double best=1e9,second=1e9;
        for(const auto& candidate:candidates) {
            const auto& old=track_.last_box;const auto& box=candidate.box;
            const float wr=box.width/static_cast<float>(old.width),hr=box.height/static_cast<float>(old.height);
            const auto delta=midpoint(box)-midpoint(old);
            const double distance=cv::norm(delta);
            if(wr<0.5f || wr>2 || hr<0.5f || hr>2 || distance>12*image.cols/160.0)continue;
            if(distance<best) {second=best;best=distance;selected=&candidate;}
            else second=std::min(second,distance);
        }
        if(second-best<3*image.cols/160.0)selected=nullptr;
        if(!selected) {
            hits_=0;first_seen_=now;
            track_.reason=candidates.empty()?"LOST":"ASSOCIATION_REJECTED";
            if(now-last_seen_>kLostMs) {track_={};track_.reason="EXPIRED";}
            return track_; // 不在同帧偷偷切换到别的黑块。
        }
    } else {
        if(candidates.empty()) {track_.reason="NO_BASE";return track_;}
        if(candidates.size()>1 && std::abs(candidates[0].box.br().y-candidates[1].box.br().y)<5*image.cols/160.0) {
            track_.reason="AMBIGUOUS";return track_;
        }
        selected=&candidates.front();track_.id=next_id_++;
    }
    if(!hits_)first_seen_=now;
    ++hits_;last_seen_=now;
    track_.observed=true;track_.current=*selected;track_.last_box=selected->box;
    if(hits_>=3 && now-first_seen_>=kConfirmMs)track_.confirmed=true;
    track_.reason=track_.confirmed?"TRACKED":"CONFIRMING";
    return track_;
}

const char* board_phase_name(BoardPhase phase) {
    switch(phase) {
    case BoardPhase::Search:return "SEARCH";case BoardPhase::Confirm:return "CONFIRM";
    case BoardPhase::Approach:return "APPROACH";case BoardPhase::Avoid:return "AVOID";
    case BoardPhase::Pass:return "PASS";case BoardPhase::Recover:return "RECOVER";
    case BoardPhase::Cooldown:return "COOLDOWN";case BoardPhase::Fault:return "FAULT";
    }
    return "FAULT";
}
BoardBypassStatus BoardBypassMachine::update(const BoardTrack& track,const BoardMotion& motion,
    cv::Size size,std::uint64_t now,const BoardBypassTuning& tuning) {
    const auto fault=[&](const char* reason) {
        status_.phase=BoardPhase::Fault;status_.action=BoardAction::Stop;status_.reason=reason;
        return status_;
    };
    const auto enter=[&](BoardPhase next) {
        status_.phase=next;phase_ms_=now;phase_m_=motion.forward_m;recovering_=false;
    };
    if(status_.phase==BoardPhase::Fault)return status_;
    const bool active=status_.phase>=BoardPhase::Avoid && status_.phase<=BoardPhase::Recover;
    if(timed_ && (now<=time_ || now-time_>kGapMs)) {
        if(active)return fault("STALE_FRAME");
        reset();
    }
    time_=now;
    if(!supported_image_size(size))return fault("BAD_INPUT");
    if(track.observed && (!track.id || track.current.box.empty() ||
        (track.current.box & cv::Rect(0,0,size.width,size.height))!=track.current.box))return fault("BAD_TARGET");
    if(active && !motion.enabled)return fault("DISABLED_DURING_BYPASS");
    if(motion.enabled) {
        if(!std::isfinite(motion.forward_m) || motion.forward_m<0 ||
            (timed_ && motion.forward_m<last_m_))return fault("BAD_ODOMETRY");
        if(!std::isfinite(tuning.avoid_m) || !std::isfinite(tuning.pass_m) ||
            !std::isfinite(tuning.cooldown_m) || tuning.avoid_m<=0 || tuning.pass_m<=0 || tuning.cooldown_m<=0 ||
            tuning.near_y<=0 || tuning.depart_y<=tuning.near_y || tuning.depart_y>=kVehicleTopY/2 ||
            tuning.recover_ms==0 || tuning.timeout_ms<=tuning.recover_ms)return fault("UNCALIBRATED");
    }
    timed_=true;last_m_=motion.forward_m;
    if(active) {
        if(now-phase_ms_>tuning.timeout_ms)return fault("PHASE_TIMEOUT");
        if(track.id && track.id!=status_.track_id)return fault("TARGET_CHANGED");
        if(motion.direction!=BoardDirection::Unknown && motion.direction!=status_.direction)
            return fault("DIRECTION_CHANGED");
    }
    if(status_.phase==BoardPhase::Cooldown) {
        status_.action=BoardAction::Normal;status_.reason="COOLDOWN";
        if(!motion.enabled) {reset();return status_;}
        if(motion.forward_m-phase_m_>=tuning.cooldown_m && !track.id)reset();
        return status_;
    }
    if(!active) {
        status_.track_id=track.id;
        status_.phase=!track.id?BoardPhase::Search:!track.confirmed?BoardPhase::Confirm:BoardPhase::Approach;
        status_.direction=BoardDirection::Unknown;status_.action=BoardAction::Observe;status_.reason=track.reason;
        if(status_.phase!=BoardPhase::Approach)return status_;
        if(!motion.enabled) {status_.reason="OBSERVE_ONLY";return status_;}
        if(motion.direction==BoardDirection::Straight) {status_.reason="STRAIGHT_UNVERIFIED";return status_;}
        if(motion.direction!=BoardDirection::Left && motion.direction!=BoardDirection::Right) {
            status_.reason="WAIT_DIRECTION";return status_;
        }
        if(!track.observed) {status_.action=BoardAction::Stop;status_.reason="TARGET_LOST";return status_;}
        status_.action=BoardAction::Approach;status_.reason="APPROACH";
        if(track.current.box.br().y< tuning.near_y*size.height/120)return status_;
        if(!motion.side_path_valid) {status_.action=BoardAction::Stop;status_.reason="NO_CLEAR_SIDE_PATH";return status_;}
        status_.direction=motion.direction;enter(BoardPhase::Avoid);
    }
    if(status_.phase==BoardPhase::Avoid || status_.phase==BoardPhase::Pass) {
        if(!motion.side_path_valid)return fault("SIDE_PATH_LOST");
        status_.action=status_.direction==BoardDirection::Left?BoardAction::KeepLeft:BoardAction::KeepRight;
        status_.reason="BYPASS";
        if(status_.phase==BoardPhase::Avoid) {
            if(!track.observed)return fault("TARGET_LOST_BEFORE_PASS");
            const auto& box=track.current.box;
            const bool opposite=status_.direction==BoardDirection::Left?
                box.x>size.width/2:box.br().x<size.width/2;
            if(box.br().y>=tuning.depart_y*size.height/120 && opposite &&
                motion.forward_m-phase_m_>=tuning.avoid_m)enter(BoardPhase::Pass);
        } else if(!track.observed && motion.forward_m-phase_m_>=tuning.pass_m) {
            enter(BoardPhase::Recover);status_.action=BoardAction::ReturnToLane;status_.reason="RECOVER";
        }
        return status_;
    }
    if(status_.phase==BoardPhase::Recover) {
        if(track.observed)return fault("TARGET_REAPPEARED");
        status_.action=BoardAction::ReturnToLane;status_.reason="WAIT_NORMAL_PATH";
        if(!motion.normal_path_valid) {
            recovering_=false;
            if(!motion.side_path_valid)return fault("NO_RECOVERY_PATH");
            return status_;
        }
        if(!recovering_) {recovering_=true;recover_ms_=now;}
        if(now-recover_ms_>=tuning.recover_ms) {
            enter(BoardPhase::Cooldown);status_.action=BoardAction::Normal;status_.reason="COOLDOWN";
        }
    }
    return status_;
}
void draw_board_track(cv::Mat& image,const BoardTrack& track,int top) {
    if(!track.id)return;
    const cv::Scalar color=track.confirmed?cv::Scalar(0,255,255):cv::Scalar(0,165,255);
    if(track.observed && track.confirmed)cv::rectangle(image,track.current.box,color,1);
    // 待确认噪点只显示确认状态；丢失帧也不画历史框，避免把候选/旧框当作识别结果。
    cv::putText(image,"BASE? #"+std::to_string(track.id)+" "+track.reason,
        {3,top+image_y(52,image.rows)},cv::FONT_HERSHEY_SIMPLEX,0.25,color,1);
}
}
