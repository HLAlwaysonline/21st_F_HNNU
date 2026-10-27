#include "vision_guidance.hpp"
#include "cruise_control.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

int main()
{
    using namespace vision;
    auto config=camera_debug_config(); config.lookahead=37;
    const StartLine start{true,92,50,110};
    const auto prefix=[](int sign) {
        GuidancePath path;
        path.result.frame=1; path.result.timestamp_ms=1000; path.result.target_y=55;
        path.reason="TARGET_MISSING"; path.path_source=PathSource::ObservedPair;
        for(int y=89;y>=65;--y) path.center.emplace_back(80+sign*(89-y),y);
        return path;
    };
    for(int sign:{-1,1})
    {
        cv::Mat image(120,160,CV_8UC1,cv::Scalar(0));
        image.rowRange(65,120).setTo(255); // 路只在目标行下方可见，不能伪造白色延长线。
        auto path=prefix(sign); const auto center=path.center;
        GuidancePredictor predictor;
        predictor.update(image,start,{},config,path,25);
        assert(path.result.valid && !path.result.target_found);
        assert(path.result.source==PathSource::TrendPrediction &&
            std::strcmp(path.reason,"DIRECTION_ONLY")==0 && path.center==center);
        assert(path.result.deviation_x2==sign*68); // 当前方向换算到55参考行，左右对称。
        auto overlay=cv::Mat(120,160,CV_8UC3,cv::Scalar(0));
        draw_guidance_path(overlay,{},{},{},{},path);
        const int x=path.result.center_x2/2;
        assert(overlay.at<cv::Vec3b>(55,x)==cv::Vec3b(0,0,255)); // 没有真实交点，不画紫点。
        // 相遇补线末端反向，也只能用补线之前的中线估计方向。
        auto meeting=prefix(sign); meeting.path_source=PathSource::EdgeMeeting;
        meeting.reason="EDGE_MEETING"; meeting.direction_prefix_size=meeting.center.size();
        for(int y=64;y>=58;--y) meeting.center.emplace_back(80+sign*(24-3*(65-y)),y);
        GuidancePredictor edge;
        edge.update(image,start,{},config,meeting,25);
        assert(meeting.result.valid && !meeting.result.target_found && meeting.center==center &&
            meeting.result.deviation_x2==sign*68);
        auto no_prefix=meeting; no_prefix.result.valid=false; no_prefix.path_source=PathSource::EdgeMeeting;
        no_prefix.reason="EDGE_MEETING"; no_prefix.direction_prefix_size=0;
        GuidancePredictor no_evidence;
        no_evidence.update(image,start,{},config,no_prefix,25);
        assert(!no_prefix.result.valid); // 只有人为连接、没有可靠前缀时仍拒绝。
        auto curve=prefix(sign);
        for(auto& p:curve.center) p.x=80+sign*0.1f*(89-p.y)*(89-p.y);
        GuidancePredictor curved;
        curved.update(image,start,{},config,curve,25);
        assert(curve.result.valid && !curve.result.target_found &&
            curve.result.deviation_x2*sign>0); // 平滑急弯不必满足12行直线假设。
        for(int fault=0;fault<8;++fault)
        {
            auto rejected=prefix(sign); auto damaged=image.clone(); CrossStraightPath cross;
            if(fault==0) damaged.at<unsigned char>(70,80+sign*19)=kRoadBlack;
            if(fault==1) damaged.at<unsigned char>(70,80+sign*19)=kRoadInvalid;
            if(fault==2) rejected.center.erase(rejected.center.begin(),rejected.center.end()-3);
            if(fault==3) { cross.candidate=true; cross.reason=CrossReason::NoUpper; }
            if(fault==4) rejected.reason="CROSS_WAIT";
            if(fault==5) rejected.center[20].x+=10;
            if(fault==6) damaged.at<unsigned char>(64,80+sign*25)=kRoadInvalid;
            if(fault==7) damaged.at<unsigned char>(64,80+sign*25+1)=kRoadInvalid;
            GuidancePredictor p; p.update(damaged,start,cross,config,rejected,25);
            assert(!rejected.result.valid);
        }
        cruise::Config cc; cc.gyro_z_sign=1; cruise::Controller controller(cc);
        cruise::Input input; input.vision_valid=input.imu_valid=true;
        input.vision_ns=input.imu_ns=995000000;
        assert(controller.step(input,input.imu_ns).status==cruise::Status::Ready);
        for(std::uint64_t now=1000000000;now<=1495000000;now+=5000000)
        {
            input.vision_ns=input.imu_ns=now;
            input.vision_predicted=path.result.source==PathSource::TrendPrediction;
            input.deviation_px=control_deviation_px(path.result);
            const auto out=controller.step(input,now);
            if(now<1495000000) assert(out.status==cruise::Status::VisionGrace &&
                out.target_yaw_dps==sign*136 && out.max_turn_mps==cc.max_turn_mps &&
                out.vision_loss_deadline_ns==1495000000);
            else assert(out.status==cruise::Status::BadVision && !out.left_pwm && !out.right_pwm);
        }
    }
    std::cout<<"PASS: current near-path direction without a false target, mirrored turn and rejection gates\n";
}
