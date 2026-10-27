#include "vision_guidance.hpp"
#include <cassert>
#include <iostream>
#include <cmath>

// 真实扫线→选择→补线入口：本帧已有直线前缀，尚差25行到前瞻；没有历史帧。
int main()
{
    using namespace vision;
    cv::Mat binary(120,160,CV_8UC1,cv::Scalar(0));
    binary.colRange(40,121).setTo(255);
    auto config=camera_debug_config(); config.lookahead=42;
    const auto start=find_start_line(binary,27,6);
    BorderTrace l,r; trace_borders(binary,start,l,r,75);
    const auto lp=process_border(l,binary.size()),rp=process_border(r,binary.size());
    const auto observed=make_road_trace(l,r,lp,rp,start,160,config,25);
    const std::vector<BorderTurn> turns; const std::vector<CornerType> types;
    auto path=select_guidance_path(binary,start,observed,{},
        {l,lp,turns,types},{r,rp,turns,types},{},{},config,1,1000,25);
    assert(!path.result.valid && path.center.back().y==75);
    GuidancePredictor predictor;
    predictor.update(binary,start,{},config,path,25);
    assert(path.result.valid && path.result.source==PathSource::TrendPrediction);
    assert(path.center.back()==cv::Point2f(80,50));
    // 当前尾部向左转，即使旧帧没有有效偏差，也按当前方向外推而非直走。
    const auto make_curve=[&]() {
        GuidancePath p;
        p.result.frame=1; p.result.timestamp_ms=1000; p.result.target_y=50;
        p.path_source=PathSource::RightNormal; p.reason="TARGET_MISSING";
        for(int y=89;y>=75;--y) p.center.emplace_back(80+0.5f*(y-75),y);
        return p;
    };
    auto curve=make_curve();
    GuidancePredictor fresh;
    fresh.update(binary,start,{},config,curve,25);
    assert(curve.result.valid && curve.result.center_x2==135 && curve.result.deviation_x2==-25);
    assert(curve.center.back()==cv::Point2f(67.5f,50));
    for(int bad:{kRoadBlack,kRoadInvalid})
    {
        auto image=binary.clone(); image.at<unsigned char>(60,73)=bad;
        auto rejected=make_curve(); const auto prefix=rejected.center;
        GuidancePredictor p; p.update(image,start,{},config,rejected,25);
        assert(!rejected.result.valid && rejected.center==prefix);
    }
    auto far=make_curve(); far.result.target_y=25;
    auto far_config=config; far_config.lookahead=67;
    GuidancePredictor long_extension; long_extension.update(binary,start,{},far_config,far,25);
    assert(far.result.valid && far.center.back()==cv::Point2f(55,25));
    auto outside=make_curve();
    for(auto& p:outside.center) p.x=50+3*(p.y-75);
    GuidancePredictor bounds; bounds.update(binary,start,{},config,outside,25);
    assert(outside.result.valid && !outside.result.target_found &&
        outside.result.source==PathSource::TrendPrediction); // 出画只给有界方向，不伪造交点。
    CrossStraightPath cross; cross.candidate=true; cross.phase=CrossPhase::UpperContinuation;
    cross.reason=CrossReason::UpperExtension;
    auto known=make_curve(); known.path_source=PathSource::CrossStraight;
    GuidancePredictor cp; cp.update(binary,start,cross,config,known,25);
    assert(known.result.valid); // 允许已核验十字中线的末端继续延伸。
    cross.reason=CrossReason::NoUpper;
    auto unknown=make_curve(); unknown.path_source=PathSource::CrossStraight;
    GuidancePredictor wait; wait.update(binary,start,cross,config,unknown,25);
    assert(!unknown.result.valid); // 不用预测伪造缺失的十字出口。
    cv::Mat big(240,320,CV_8UC1,cv::Scalar(0)); big.colRange(80,241).setTo(255);
    DebugConfig big_config; big_config.lookahead=84;
    const StartLine big_start{true,184,80,240};
    auto scaled=make_curve(); scaled.center.clear(); scaled.result.target_y=100;
    for(int y=179;y>=150;--y) scaled.center.emplace_back(160+0.5f*(y-150),y);
    GuidancePredictor reference_size; reference_size.update(big,big_start,{},big_config,scaled,50);
    assert(scaled.result.valid && scaled.center.back()==cv::Point2f(135,100));
    std::cout<<"PASS: current center prefix extends 25 rows without deviation history\n";
}
