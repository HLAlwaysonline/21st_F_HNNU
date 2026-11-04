#include "vision_ring_patch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <opencv2/imgproc.hpp>

namespace vision
{
namespace
{
cv::Point discovery_a(const BorderTrace&,const StartLine&,int,RingSide);
// 同一像素取整/白区检查供AP、阶段2和自动回放共用；不改二值图。
cv::Point blocked_patch_pixel(const cv::Mat& binary, const RingPatch& patch, RingSide side)
{
    const bool mirror=side==RingSide::Right;
    cv::Point previous;
    bool first=true;
    for (const auto q:patch.points)
    {
        const int x=static_cast<int>(std::lround(mirror?binary.cols-1-q.x:q.x));
        const cv::Point p(mirror?binary.cols-1-x:x,static_cast<int>(q.y));
        if (p.x<0 || p.x>=binary.cols || p.y<0 || p.y>=binary.rows) return p;
        if (first) { previous=p;first=false; }
        cv::LineIterator line(binary,previous,p,8);
        for (int i=0;i<line.count;++i,++line)
            if (**line!=kRoadWhite || vehicle_occluded(line.pos().x,line.pos().y,binary.size())) return line.pos();
        previous=p;
    }
    return {-1,-1};
}
}

bool RingPatchMachine::start(RingSide side)
{
    if(status_.stage!=RingPatchStage::Normal || (side!=RingSide::Left && side!=RingSide::Right))return false;
    status_={RingPatchStage::Discover,side};confirming_=false;discovery_by_runs_=false;
    discovery_lost_ms_=0;
    first_a_=first_p_=last_v_=initial_v_={-1,-1};
    v_moved_=false;return true;
}
bool RingPatchMachine::advance(RingPatchStage next)
{
    if(status_.stage==RingPatchStage::Normal)return false;
    const auto expected=status_.stage==RingPatchStage::Leaving?RingPatchStage::Normal:
        static_cast<RingPatchStage>(static_cast<unsigned>(status_.stage)+1);
    if(next!=expected)return false;
    status_.stage=next;confirming_=false;
    discovery_by_runs_=false;
    discovery_lost_ms_=0;
    last_v_=initial_v_={-1,-1};v_moved_=false;
    if(next!=RingPatchStage::FirstSeen) first_a_=first_p_={-1,-1};
    if(next==RingPatchStage::Normal)status_.side=RingSide::None;
    return true;
}
RingPatch make_ring_patch(const RingPatchStatus& status,const RingPatchFeatures& f,
    const StartLine& start,cv::Size size,int top_y)
{
    RingPatch patch;
    const bool normal=status.stage==RingPatchStage::Normal;
    if(!supported_image_size(size) || !start.valid || top_y<0 || start.y>=size.height || top_y>=start.y ||
        start.left_x<0 || start.left_x>=start.right_x || start.right_x>=size.width ||
        static_cast<unsigned>(status.stage)>6 || (normal?status.side!=RingSide::None:
        status.side!=RingSide::Left && status.side!=RingSide::Right))return patch;
    const bool left=status.side==RingSide::Left;
    const auto outer=left?RingSide::Right:RingSide::Left;
    cv::Point2f from,to;
    switch(status.stage) {
    case RingPatchStage::FirstSeen: from=f.a;to=f.p;patch.boundary=status.side;break;
    case RingPatchStage::InitialEntry:
        from={left?(start.right_x+size.width-1)*.5f:start.left_x*.5f,float(start.y)};
        to=f.entry_v;patch.boundary=outer;break;
    case RingPatchStage::InnerExit:
        from=f.inner_v;to=cv::Point(left?0:size.width-1,58*(size.width/160));patch.boundary=outer;break;
    case RingPatchStage::Leaving:
        from={float(left?start.left_x:start.right_x),float(start.y)};
        to=f.outer_v;patch.boundary=status.side;break;
    case RingPatchStage::Normal: case RingPatchStage::Discover: case RingPatchStage::Inside:
        patch.reason=RingPatchReason::NoPatch;return patch;
    }
    const auto inside=[&](cv::Point2f q) {return q.x>=0 && q.x<size.width && q.y>=top_y && q.y<=start.y;};
    if(!inside(from) || !inside(to)) {patch.reason=RingPatchReason::MissingFeature;patch.boundary=RingSide::None;return patch;}
    if(from.y<to.y)std::swap(from,to);
    if(from.y==to.y) {
        const int n=std::max(1,int(std::ceil(std::abs(to.x-from.x))));
        for(int i=0;i<=n;++i)patch.points.push_back(from+(to-from)*(float(i)/n));
    } else {
        patch.points.reserve(static_cast<std::size_t>(from.y-to.y+1));
        for(int y=int(from.y);y>=to.y;--y) {
            const float t=(from.y-y)/(from.y-to.y);patch.points.emplace_back(from.x+t*(to.x-from.x),y);
        }
    }
    patch.reason=RingPatchReason::Ready;return patch;
}

const char* ring_ap_reason_name(RingAPReason reason)
{
    switch (reason)
    {
    case RingAPReason::NoA: return "NO_A";
    case RingAPReason::NoP: return "NO_P";
    case RingAPReason::NoV: return "NO_V";
    case RingAPReason::OuterMissing: return "OUTER_MISSING";
    case RingAPReason::OuterCurved: return "OUTER_CURVED";
    case RingAPReason::PatchBlocked: return "PATCH_BLOCKED";
    case RingAPReason::Ready: return "READY";
    case RingAPReason::Approach: return "APPROACH";
    default: return "BAD_INPUT";
    }
}

static RingAPResult locate_ring_points(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const RingPatchStatus& status, int top_y,
    bool points_only=false, const RingPatchTuning& tuning = {},
    cv::Point previous_a={-1,-1}, cv::Point previous_p={-1,-1}, bool inferred_boundary=false,
    cv::Point previous_v={-1,-1}, bool partial_island=false)
{
    // ponytail: 单帧候选；自动入环前另验时序，Ready不能直接触发状态切换。
    RingAPResult result;
    const RingSide side=status.side;
    if (binary.type() != CV_8UC1 || !supported_image_size(binary.size()) || !start.valid ||
        top_y < 0 || start.y >= binary.rows || top_y >= start.y || start.left_x < 0 ||
        start.left_x >= start.right_x || start.right_x >= binary.cols ||
        (side != RingSide::Left && side != RingSide::Right)) return result;
    const bool mirrored = side == RingSide::Right;
    const auto cx = [&](int x) { return mirrored ? binary.cols - 1 - x : x; };
    bool unknown_support=false;
    // 输入类型/尺寸已在上方核验；内循环仅检查坐标和像素值，避免每点重复校验Mat。
    const auto pixel = [&](int x,int y) {
        if(x<0 || x>=binary.cols || y<0 || y>=binary.rows)return kRoadInvalid;
        const int value=binary.ptr<unsigned char>(y)[cx(x)];
        if(value==kRoadBlack || value==kRoadWhite)return value;
        unknown_support=true;return kRoadInvalid;
    };
    const auto white = [&](int x, int y) { return pixel(x,y) == kRoadWhite; };
    const auto& inner = mirrored ? right : left;
    const auto& outer = mirrored ? left : right;
    if (left.points.empty() || right.points.empty() || left.points.size() > 2401 || right.points.size() > 2401 ||
        left.stop_reason==BorderStopReason::InvalidSeed || right.stop_reason==BorderStopReason::InvalidSeed ||
        left.points.front() != cv::Point(start.left_x,start.y) ||
        right.points.front() != cv::Point(start.right_x,start.y)) return result;
    const int scale=binary.cols/160, support=4*scale;
    const bool discovering=status.stage==RingPatchStage::Discover;
    const bool first=discovering || status.stage==RingPatchStage::FirstSeen;
    const bool leaving=status.stage==RingPatchStage::Leaving;
    const bool entry=status.stage==RingPatchStage::InitialEntry || leaving;
    const int search=(leaving?tuning.outer_track_step:entry?tuning.entry_track_step:12)*scale;
    auto& tip=leaving?result.features.outer_v:result.features.entry_v;
    const bool tracking_entry=entry && previous_v.x>=0;
    if(tracking_entry && (previous_v.x>=binary.cols || previous_v.y<top_y || previous_v.y>start.y))return result;
    // 复用首次无效采样之前的轮廓，逐行索引只建一次，不用画框辅助段伪造A点。
    std::array<int,240> ir, ix, outside, px, black_width;
    ir.fill(-1); ix.fill(-1); outside.fill(-1); px.fill(-1); black_width.fill(0);
    if(!tracking_entry)for (const auto* border : {&inner,&outer})
        for (std::size_t i=0; i<observed_border_size(*border); ++i)
        {
            const auto p=border->points[i];
            if (p.x<0 || p.x>=binary.cols || p.y<top_y || p.y>start.y || !white(cx(p.x),p.y)) return result;
            if (i && (std::abs(p.x-border->points[i-1].x)>1 || std::abs(p.y-border->points[i-1].y)>1)) return result;
            auto& rows = border==&inner ? ir : outside;
            if (rows[p.y]<0)
            {
                rows[p.y]=cx(p.x);
                if (border==&inner) ix[p.y]=static_cast<int>(i);
            }
        }
    const bool following=first && previous_a.x>=0;
    const bool tracking_p=following && previous_p.x>=0;
    cv::Point from(side==RingSide::Left?start.right_x:start.left_x,start.y);
    if (first)
    {
        int a_index=-1;
        result.reason=RingAPReason::NoA;
        for (int y=start.y-1; y>=top_y && a_index<0; --y)
        {
            if (ir[y+1]<0 || (ir[y]>=0 && ir[y+1]-ir[y]<tuning.a_drop*scale)) continue;
            const int seed=ix[y+1], count=static_cast<int>(observed_border_size(inner));
            for (int i=std::max(support,seed-search); i<=std::min(count-support-1,seed+search); ++i)
            {
                const auto p=inner.points[i], before=inner.points[i-support], after=inner.points[i+support];
                if (before.y-p.y>=2*scale && cx(p.x)>=cx(before.x) && cx(p.x)-cx(after.x)>=3*scale &&
                    after.y>=p.y-2*scale && p.y<=start.y-8*scale &&
                    (a_index<0 || cx(p.x)>cx(inner.points[a_index].x))) a_index=i;
            }
        }
        // 游程已确认的右环继续复用同一斜视A检测，不把发现和AP交接割开。
        if(partial_island && mirrored && discovering && a_index<0) {
            const auto a=discovery_a(inner,start,binary.cols,side);
            if(a.x>=0 && a.y<=start.y-8*scale)
                for(int i=0;i<int(observed_border_size(inner));++i)
                    if(inner.points[i]==a) {a_index=i;break;}
        }
        if(a_index>=0 && following) {
            const auto a=inner.points[a_index];
            if(std::abs(a.x-previous_a.x)>search || a.y<previous_a.y-support || a.y>previous_a.y+search)
                a_index=-1;
        }
        if (a_index<0 && !points_only && !following) return result;
        int min_y=start.y;
        bool forward=true;
        for (int i=0; i<=a_index; ++i)
        {
            min_y=std::min(min_y,inner.points[i].y);
            if (inner.points[i].y-min_y>scale) forward=false;
        }
        if (a_index>=0 && forward)
        {
            from=inner.points[a_index];
            result.features.a=from;
        }
        else if (following)
        {
            from=previous_a;
            result.features.a=previous_a;
            result.features.a_held=true;
        }
        else if (!points_only) return result; // 先绕回头弯的轮廓不是初见入口。
    }
    const bool far_a=discovering && result.features.a.y<tuning.a_near_y*scale;
    // P取主赛道白段左端的凸点，不取绕大白弯的外轮廓，也不从黑岛中心取点。
    // 只在ROI内扫描外侧实测边界以内的行；不复制/旋转图像，不改黑白像素。
    if(!tracking_entry)for (int y=top_y; y<=start.y; ++y)
    {
        int r=outside[y];
        if (r<=0 || r>=binary.cols-1 || !white(r,y)) { outside[y]=-1; continue; }
        const int limit=std::min(binary.cols-2,r+2*scale);
        while (r<limit && white(r+1,y)) ++r;
        if (pixel(r+1,y)!=kRoadBlack) { outside[y]=-1; continue; }
        outside[y]=r;
        if (!following && y>from.y-5*scale) continue; // 已接近入口时，P丢失也要保留近端行供当前V续查。
        int x=r;
        while (x>=0 && white(x,y)) --x;
        if (x<5*scale || r-x<6*scale || pixel(x,y)!=kRoadBlack) continue;
        int end=x;
        while (end>=0 && pixel(end,y)==kRoadBlack) --end;
        px[y]=x+1; black_width[y]=x-end;
    }
    const auto straight_outer=[&](int target_y) {
        double sy=0,sx=0,syy=0,sxy=0;
        for(int y=target_y;y<=start.y;++y) {
            if(outside[y]<0)return RingAPReason::OuterMissing;
            sy+=y;sx+=outside[y];syy+=double(y)*y;sxy+=double(y)*outside[y];
        }
        const int count=start.y-target_y+1;
        if(count<2)return RingAPReason::OuterMissing;
        const double slope=(count*sxy-sy*sx)/(count*syy-sy*sy),intercept=(sx-slope*sy)/count;
        for(int y=target_y;y<=start.y;++y)
            if(std::abs(outside[y]-(slope*y+intercept))>tuning.outer_tolerance*scale)
                return RingAPReason::OuterCurved;
        return RingAPReason::Ready;
    };
    // 沿黑岛外轮廓核验闭合；倾斜后同一行可有多个黑段，不能误当成外部支路。
    // 仅使用固定几个点/方向，不建立整图标签、队列或图像副本。
    const auto enclosed = [&](int x,int y,bool clipped_inner=false,bool must_attach=false) {
        if(must_attach) {
            int left=x;
            while(left>0 && pixel(left-1,y)==kRoadBlack)--left;
            if(left==0)return !unknown_support;
            if(unknown_support)return false;
        }
        const cv::Point step[]={{0,-1},{1,-1},{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1}};
        cv::Point p(x,y),first_next;int back=2,first_back=-1;
        int min_x=x,max_x=x,min_y=y,max_y=y;
        const auto known=[&]() {
            for(int row=min_y;row<=max_y;++row)for(int col=min_x;col<=max_x;++col)
                if(pixel(col,row)==kRoadInvalid)return false;
            return true;
        };
        for(int count=0;count<8*(binary.cols+binary.rows);++count)
        {
            if(must_attach) {
                // 组件可同时接触裁剪上下沿；触边本身既不证明、也不否定连接。
                // 只沿ROI内实测黑边走，真正走到内侧画框才接受。
                if(p.x<0 || p.x>=binary.cols || p.y<top_y || p.y>start.y)return false;
                if(p.x==0)return !unknown_support;
            } else if(p.x<0 || (p.x==0 && !clipped_inner) || p.x>=binary.cols-1 || p.y<=top_y || p.y>=start.y)return false;
            min_x=std::min(min_x,p.x);max_x=std::max(max_x,p.x);
            min_y=std::min(min_y,p.y);max_y=std::max(max_y,p.y);
            const auto outside=[&](cv::Point q) {
                return must_attach && (q.x<0 || q.x>=binary.cols || q.y<top_y || q.y>start.y);
            };
            for(const auto delta:step)
                if(!outside(p+delta) && !(clipped_inner && p.x+delta.x<0) &&
                    pixel(p.x+delta.x,p.y+delta.y)==kRoadInvalid)return false;
            int previous=back;bool found=false;
            for(int i=1;i<=8;++i)
            {
                const int direction=(back+i)%8;const auto next=p+step[direction];
                if(outside(next) || (clipped_inner && next.x<0) || white(next.x,next.y)) {previous=direction;continue;}
                const auto delta=p+step[previous]-next;
                int next_back=0;while(next_back<8 && step[next_back]!=delta)++next_back;
                if(next_back==8)return false;
                if(first_back<0) {first_next=next;first_back=next_back;}
                else if(next==first_next && next_back==first_back)return !must_attach && known();
                p=next;back=next_back;found=true;break;
            }
            if(!found)return !must_attach && known();
        }
        return false; // 有向轮廓未闭合或过于复杂，不无限追踪。
    };
    const auto upper_support=[&](int x,int y) {
        // 两行8邻接支持，容许斜边像素台阶；固定竖直像素会漏掉细V。
        for(int dx=-scale;dx<=scale;++dx)if(pixel(x+dx,y-scale)==kRoadBlack)
            for(int next=-scale;next<=scale;++next)
                if(pixel(x+dx+next,y-2*scale)==kRoadBlack)return true;
        return false;
    };
    if(tracking_entry)
    {
        // 已确认上方支路：只在最后实测V附近查本帧末端；不依赖近端已截断的外边线。
        const cv::Point previous(cx(previous_v.x),previous_v.y);
        const int x0=std::max(3*scale,previous.x-support),x1=std::min(binary.cols-2*scale,previous.x+search);
        const int y0=std::max(top_y+2*scale,previous.y-search),y1=std::min(start.y-2*scale,previous.y+search);
        for(int y=y0-2*scale;y<=y1+2*scale;++y)for(int x=x0-3*scale;x<=x1+scale;++x)
            if(pixel(x,y)==kRoadInvalid)return result; // Unknown不能计为V离场。
        bool found=false;
        // 入环取最下端；出环取突出端，4比例像素内保留较低点，容许倾斜后的横向台阶。
        for(int y=y1;y>=y0 && (!found || leaving);--y)for(int x=x1;x>=x0;--x)
        {
            if(!white(x,y) || pixel(x-1,y)!=kRoadBlack || !upper_support(x-1,y))continue;
            bool below=true;
            for(int dy=1;dy<=2*scale && below;++dy)for(int dx=-3*scale;dx<=scale;++dx)
                if(!white(x+dx,y+dy)) {below=false;break;}
            // 闭合小黑块不能冒充该V；沿本帧黑轮廓核验连到内侧画框，固定步数保护。
            if(below && (!found || x>cx(tip.x)+support) && enclosed(x-1,y,false,true))
            {tip={cx(x),y};found=true;break;}
        }
        result.reason=RingAPReason::NoV;
        if(unknown_support) {result.reason=RingAPReason::BadInput;return result;}
        if(!found)return result;
        result.patch=make_ring_patch(status,result.features,start,binary.size(),top_y);
        result.reason=result.patch.reason==RingPatchReason::Ready?RingAPReason::Ready:RingAPReason::NoV;
        return result;
    }
    const int gap=3*scale;
    // 起扫处1像素尖刺可能使外边界立即折回。已确认阶段2时，仅在旧P附近
    // 查本帧黑→白凸缘，并核验黑岛轮廓（仅内侧允许已离场）；不补造外边界。
    const bool local_p=tracking_p && observed_border_size(outer)<8u*scale &&
        outer.invalid_samples==0 && outer.points.back().y==start.y &&
        (outer.stop_reason==BorderStopReason::BelowStart || outer.stop_reason==BorderStopReason::MetOther);
    if(local_p)
        for(int y=std::max(top_y,previous_p.y-std::min(tuning.p_track_step*scale,2*gap)-gap);
            y<=std::min(start.y,previous_p.y+tuning.p_track_step*scale+gap);++y)
            for(int x=std::max(5*scale,previous_p.x-tuning.p_track_step*scale);
                x<=std::min(binary.cols-6*scale,previous_p.x+support);++x)
            {
                if(!white(x,y) || pixel(x-1,y)!=kRoadBlack)continue;
                int r=x;while(r<x+6*scale && white(r,y))++r;
                if(r<x+6*scale)continue;
                int end=x-1;
                while(end>=0 && pixel(end,y)==kRoadBlack)--end;
                if(x-1-end<tuning.island_width*scale)continue;
                px[y]=x;black_width[y]=x-1-end;
            }
    int py=-1;
    // 阶段3/6只找同形支路V，不运行P候选/黑岛闭合检查。
    const int p_bottom=tracking_p?start.y-gap:from.y-8*scale;
    // 初见须封闭且突出；确认后沿局部凸缘追踪同一P，容许岛边变平或离开裁剪区。
    // 追踪窗口限制每帧位移及反向跳变；当前P缺失时不返回旧P。
    for (int y=p_bottom; !entry && (tracking_p || !result.features.a_held) && y>=top_y+gap; --y)
    {
        if(px[y]<0 || px[y-gap]<0 || px[y+gap]<0 || black_width[y]<tuning.island_width*scale)continue;
        if(tracking_p) {
            if(px[y]<std::max(px[y-gap],px[y+gap]) || px[y]<=std::min(px[y-gap],px[y+gap]) ||
                px[y]<previous_p.x-tuning.p_track_step*scale ||
                px[y]>previous_p.x+std::min(tuning.p_track_step*scale,support) ||
                y<previous_p.y-std::min(tuning.p_track_step*scale,2*gap) ||
                y>previous_p.y+tuning.p_track_step*scale)continue;
            // 仍取本帧黑岛凸点；已确认的右P允许同一岛边裁出右侧，追踪窗及上下沿保护不变。
            if((py<0 || px[y]>px[py]) && enclosed(px[y]-1,y,result.features.a_held || mirrored))py=y;
        } else if(px[y]-std::max(px[y-gap],px[y+gap])>=tuning.p_prominence*scale &&
            // 仅已确认游程的右环阶段1可容许岛边裁出右侧；上下沿/对侧/Unknown仍拒绝。
            (py<0 || px[y]>px[py]) && enclosed(px[y]-1,y,partial_island && mirrored && discovering)) py=y;
    }
    result.reason=RingAPReason::NoP;
    if(far_a) {
        // 远处仍检查封闭且突出的黑岛和对侧直边，避免十字误判；不保留P或生成AP。
        if(py>=0) {
            result.reason=straight_outer(py);
            if(result.reason==RingAPReason::Ready)result.reason=RingAPReason::Approach;
        }
        return result;
    }
    if (py>=0) result.features.p={cx(px[py]),py};
    if (points_only || entry || following)
    {
        if(!points_only && (first || leaving)) {
            // 首次交接也接受细尖端/较长支路；沿已有行索引找，不另扫整图。
            const int bottom=first && result.features.p.x>=0?
                std::min(start.y-support,result.features.p.y-2*support):start.y-support;
            for(int y=bottom;y>=top_y+2*scale;--y) {
                const int x=px[y];
                if(x<3*scale || x>binary.cols-1-scale ||
                    (first && result.features.p.x>=0 && x<cx(result.features.p.x)+support) ||
                    !upper_support(x-1,y))continue;
                bool below=true;
                for(int dy=1;dy<=2*scale && below;++dy)for(int dx=-3*scale;dx<=scale;++dx)
                    if(!white(x+dx,y+dy)) {below=false;break;}
                if(below && (tip.x<0 || x>cx(tip.x)+(leaving?support:0)) && enclosed(x-1,y,false,true)) {
                    tip={cx(x),y};
                    if(!leaving)break; // 入口沿用最低尖端；出环初见取主白段最突出的支路尖端。
                }
            }
        } else {
        // 近端八邻域可能先沿画框绕行：内侧V从同一外侧实测轮廓所限定的白段续找，
        // 必须能在上方support行内连到内侧画框；封闭岛尖端不能充当V。
        for (int y=start.y-support; y>=top_y+support; --y)
        {
            if (px[y]<0 || px[y+1]<0 || px[y-support]<0 || px[y]-px[y+1]<6*scale ||
                std::abs(px[y-support]-px[y])>4*scale || black_width[y]<4*scale) continue;
            int x=px[y]-1;
            bool attached=false;
            for (int row=y;row>=y-support;--row)
            {
                if (pixel(x,row)!=kRoadBlack) break;
                while (x>0 && pixel(x-1,row)==kRoadBlack) --x;
                if (x==0) { attached=true;break; }
            }
            if (attached) { result.features.entry_v={cx(px[y]),y};break; }
        }
        }
        const int count=static_cast<int>(observed_border_size(outer));
        for (int i=support;points_only && i+support<count;++i)
        {
            const auto p=outer.points[i], before=outer.points[i-support], after=outer.points[i+support];
            if (cx(before.x)-cx(p.x)>=3*scale && cx(after.x)-cx(p.x)>=3*scale &&
                before.y-p.y>=2*scale && p.y-after.y>=2*scale)
            { result.features.outer_v=p;break; }
        }
        if (points_only) return result;
    }
    const int target_y=entry?tip.y:py;
    result.reason=entry?RingAPReason::NoV:RingAPReason::NoP;
    if (target_y<0) return result;
    if(local_p || leaving) {
        result.patch=make_ring_patch(status,result.features,start,binary.size(),top_y);
        result.reason=result.patch.reason==RingPatchReason::Ready?RingAPReason::Ready:RingAPReason::NoP;
        return result;
    }
    // 外侧必须有完整同行支持且近似直线；单帧A/P不是自动确认环岛的充分条件。
    result.reason=straight_outer(target_y);
    if(result.reason!=RingAPReason::Ready)return result;
    auto patch=make_ring_patch(discovering?RingPatchStatus{RingPatchStage::FirstSeen,side}:status,
        result.features,start,binary.size(),top_y);
    result.reason=RingAPReason::PatchBlocked;
    if (patch.reason!=RingPatchReason::Ready || patch.points.empty()) return result;
    if (!inferred_boundary && !entry && blocked_patch_pixel(binary,patch,side)!=cv::Point(-1,-1)) return result;
    result.patch=std::move(patch);
    result.reason=RingAPReason::Ready;
    return result;
}

RingAPResult locate_ring_ap(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, RingSide side, int top_y,
    const RingPatchTuning& tuning)
{
    return locate_ring_points(binary,start,left,right,{RingPatchStage::FirstSeen,side},top_y,false,tuning);
}

RingPatchFeatures locate_ring_landmarks(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, RingSide side, int top_y)
{
    return locate_ring_points(binary,start,left,right,{RingPatchStage::FirstSeen,side},top_y,true).features;
}

RingAPResult locate_ring_entry(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const RingPatchStatus& status, int top_y,
    const RingPatchTuning& tuning,cv::Point previous_v)
{
    if (status.stage!=RingPatchStage::InitialEntry && status.stage!=RingPatchStage::Leaving) return {};
    return locate_ring_points(binary,start,left,right,status,top_y,false,tuning,{-1,-1},{-1,-1},true,previous_v);
}

namespace {
bool known_border(const cv::Mat& image,const BorderTrace& border,int top,int bottom)
{
    if(border.points.empty() || border.points.size()>2401 ||
        border.invalid_samples>border.frame_edge_samples)return false;
    for(std::size_t i=0;i<observed_border_size(border);++i) {
        const auto p=border.points[i];
        if(p.y<top || p.y>bottom || road_pixel_at(image,p.x,p.y)!=kRoadWhite)return false;
        if(i && std::max(std::abs(p.x-border.points[i-1].x),std::abs(p.y-border.points[i-1].y))>1)return false;
    }
    return true;
}
cv::Point later_v(const BorderTrace& border,cv::Size size,RingSide side,int prominence,
    cv::Point previous,int step)
{
    const int scale=size.width/160,gap=6*scale;
    const auto x=[&](cv::Point p) {return side==RingSide::Left?p.x:size.width-1-p.x;};
    cv::Point best(-1,-1);
    const int count=int(observed_border_size(border));
    for(int i=gap;i+gap<count;++i) {
        const auto p=border.points[i],a=border.points[i-gap],b=border.points[i+gap];
        if(vehicle_occluded(p.x,p.y,size) || vehicle_occluded(a.x,a.y,size) || vehicle_occluded(b.x,b.y,size) ||
            x(a)-x(p)<prominence*scale || x(b)-x(p)<prominence*scale ||
            a.y<p.y || b.y>p.y-scale || a.y-b.y<2*scale)continue;
        if(previous.x>=0 && std::max(std::abs(p.x-previous.x),std::abs(p.y-previous.y))>step*scale)continue;
        if(best.x<0 || x(p)<x(best))best=p;
    }
    return best;
}

// 同行突跳不足时，从已扫前向轮廓补查下拐点；用于发现及已确认右环的AP交接。
// 保留4像素支撑与来向55度限制；整数比较外转至少45度，不再平滑/重采样。
cv::Point discovery_a(const BorderTrace& border,const StartLine& start,int width,RingSide side) {
    const int scale=width/160,gap=4*scale;
    const auto x=[&](cv::Point p) {return side==RingSide::Right?width-1-p.x:p.x;};
    int min_y=start.y;
    for(int i=0;i+gap<int(observed_border_size(border));++i) {
        const auto p=border.points[i];min_y=std::min(min_y,p.y);
        if(p.y>min_y+scale)break; // 绕回后的远支路不算当前下拐点。
        if(i<gap || p.y>start.y-2*scale)continue; // 近下沿的第二个下角同样必须否决。
        const auto before=border.points[i-gap],after=border.points[i+gap];
        const int ux=x(p)-x(before),uy=p.y-before.y,vx=x(after)-x(p),vy=after.y-p.y;
        const int cross=ux*vy-uy*vx,dot=ux*vx+uy*vy;
        if(uy<=-2*scale && std::abs(ux)*7<=-uy*10 && vx<=-3*scale && vy>=-2*scale &&
            cross<0 && -cross>=dot)return p;
    }
    return {-1,-1};
}

bool right_entry_runs(const cv::Mat& image,const StartLine& start,const BorderTrace& left,cv::Point a,int top) {
    const int scale=image.cols/160,minimum=2*scale;
    if(a.x<0 || a.y>start.y-8*scale)return false; // 入环候选仍保留原近端余量。
    if(observed_border_size(left)<9u*scale)return false;
    std::array<int,240> rows;rows.fill(-1);
    int opposite_y=start.y;
    for(std::size_t i=0;i<observed_border_size(left);++i) {
        const auto p=left.points[i];
        if(p.y>opposite_y+scale)break;
        opposite_y=std::min(opposite_y,p.y);
        if(rows[p.y]<0)rows[p.y]=p.x;
    }
    if(opposite_y>a.y-4*scale)return false;
    const auto column=[&](int x,int bottom,int first,int count) {
        int color=first,length=0,run=0,white_bottom=-1,island_y=-1;
        for(int y=bottom;y>=top;--y) {
            const int value=image.ptr<unsigned char>(y)[x];
            if(value!=kRoadBlack && value!=kRoadWhite)return false;
            if(value==color) {
                ++length;
            } else {
                if(length<minimum || run==count-1)return false;
                if((count==5 && run==2) || (count==4 && run==1))island_y=y+(length+1)/2;
                color=value;length=1;++run;
                if(count==5 && run==1)white_bottom=y;
                // 第一段白须覆盖本次A，中央黑岛在A前方，不能拼上另一处支路图案。
                if(count==5 && run==2 && (y>=a.y || a.y>white_bottom))return false;
            }
        }
        // 最后一黑须连续到ROI上沿，不能在另一条白色支路前提前宣布成功。
        if(run!=count-1 || length<minimum || island_y<top || rows[island_y]<0)return false;
        const auto row=image.ptr<unsigned char>(island_y);int edge=rows[island_y];
        while(edge<image.cols && row[edge]==kRoadWhite)++edge;
        if(edge-rows[island_y]<6*scale || edge>x)return false;
        // 中央黑段必须是从本帧左边线穿过白色主赛道遇到的第一段黑，不能跨其他支路。
        for(int col=edge;col<=x;++col)if(row[col]!=kRoadBlack)return false;
        return true;
    };
    // 两相邻列同时满足，避免单列噪点；只查右侧，逐2比例像素取列，不分配图像/容器。
    for(int x=std::max(start.right_x+scale,a.x);x+scale<image.cols;x+=2*scale)
        if(column(x,start.y,kRoadBlack,5) && column(x+scale,start.y,kRoadBlack,5))return true;
    for(int x=a.x;x+scale<image.cols;x+=2*scale)
        if(column(x,a.y-scale,kRoadWhite,4) && column(x+scale,a.y-scale,kRoadWhite,4))return true;
    return false;
}

}
void RingPatchMachine::reset() {*this=RingPatchMachine{};}
RingPatchFrame RingPatchMachine::update(const cv::Mat& binary,const StartLine& start,
    const BorderTrace& left,const BorderTrace& right,std::uint64_t now,int top,
    const RingPatchTuning& tuning)
{
    RingPatchFrame frame;frame.status=status_;
    if(binary.type()!=CV_8UC1 || !supported_image_size(binary.size()) || !start.valid ||
        top<0 || top>=start.y || start.y>=binary.rows || start.left_x<0 ||
        start.left_x>=start.right_x || start.right_x>=binary.cols ||
        left.points.empty() || right.points.empty() ||
        left.points.front()!=cv::Point(start.left_x,start.y) || right.points.front()!=cv::Point(start.right_x,start.y) ||
        (timed_ && now<=last_ms_)) {confirming_=false;return frame;}
    if(timed_ && now-last_ms_>500) {
        if(discovery_by_runs_ && status_.stage==RingPatchStage::Discover) {
            reset();frame={};frame.reason=RingFrameReason::Ordinary;return frame;
        }
        confirming_=v_moved_=false;
        first_a_=first_p_=last_v_=initial_v_={-1,-1};
    }
    timed_=true;last_ms_=now;
    const int scale=binary.cols/160;
    const auto confirm=[&](bool event,RingSide side,unsigned stage) {
        if(!event) {confirming_=false;return false;}
        if(!confirming_ || confirming_side_!=side) {
            confirming_=true;confirming_side_=side;confirm_ms_=now;return false;
        }
        return now-confirm_ms_>=static_cast<unsigned>(tuning.confirm_ms[stage]);
    };
    const auto identified=[](const RingAPResult& p) {
        return p.reason==RingAPReason::Ready || p.reason==RingAPReason::PatchBlocked;
    };
    RingAPResult ap;RingPatchFeatures f;
    if(status_.stage==RingPatchStage::Normal) {
        auto l=locate_ring_points(binary,start,left,right,{RingPatchStage::Discover,RingSide::Left},top,false,tuning);
        auto r=locate_ring_points(binary,start,left,right,{RingPatchStage::Discover,RingSide::Right},top,false,tuning);
        if(l.reason==RingAPReason::BadInput || r.reason==RingAPReason::BadInput) {confirming_=false;return frame;}
        const auto la=l.features.a.x>=0?l.features.a:discovery_a(left,start,binary.cols,RingSide::Left);
        const auto ra=r.features.a.x>=0?r.features.a:discovery_a(right,start,binary.cols,RingSide::Right);
        if(la.x>=0 && ra.x>=0) {confirming_=false;frame.reason=RingFrameReason::Ambiguous;return frame;}
        const bool lc=identified(l) || l.reason==RingAPReason::Approach,
            complete_right=identified(r) || r.reason==RingAPReason::Approach,
            rc=complete_right || right_entry_runs(binary,start,left,ra,top);
        if(lc==rc) {confirming_=false;frame.reason=lc?RingFrameReason::Ambiguous:RingFrameReason::Ordinary;return frame;}
        const auto side=lc?RingSide::Left:RingSide::Right;
        ap=lc?std::move(l):std::move(r);
        if(!lc && ap.features.a.x<0)ap.features.a=ra;
        if(!confirm(true,side,1)) {frame.reason=RingFrameReason::Ordinary;return frame;}
        this->start(side);discovery_by_runs_=!lc && !complete_right;frame.transitioned=true;f=ap.features;
    } else if(status_.stage==RingPatchStage::Discover || status_.stage==RingPatchStage::FirstSeen) {
        ap=locate_ring_points(binary,start,left,right,status_,top,false,tuning,
            status_.stage==RingPatchStage::Discover?cv::Point(-1,-1):first_a_,
            status_.stage==RingPatchStage::Discover?cv::Point(-1,-1):first_p_,true,{-1,-1},discovery_by_runs_);
        f=ap.features;
        if(discovery_by_runs_ && status_.stage==RingPatchStage::Discover) {
            // 仅游程确认的右环：复用当前轮廓/游程，目标缺失本身不能清空发现。
            const bool evidence=ap.reason!=RingAPReason::BadInput && f.a.x>=0 && !f.a_held &&
                (identified(ap) || ap.reason==RingAPReason::Approach || right_entry_runs(binary,start,left,f.a,top));
            if(evidence)discovery_lost_ms_=0;
            else if(!discovery_lost_ms_)discovery_lost_ms_=now;
            // 复用发现确认时长（默认80ms）为连续缺证据宽限；不累加零散合格帧。
            if(discovery_lost_ms_ && now-discovery_lost_ms_>=static_cast<unsigned>(tuning.confirm_ms[1])) {
                reset();frame={};frame.reason=RingFrameReason::Ordinary;return frame;
            }
        }
        if(ap.reason==RingAPReason::BadInput) {confirming_=false;return frame;}
    } else if(status_.stage==RingPatchStage::InitialEntry || status_.stage==RingPatchStage::Leaving) {
        ap=locate_ring_entry(binary,start,left,right,status_,top,tuning,last_v_);
        if(ap.reason==RingAPReason::BadInput) {confirming_=false;return frame;}
        f=ap.features;
    } else {
        const auto& outer=status_.side==RingSide::Left?right:left;
        if(!known_border(binary,outer,top,start.y)) {confirming_=false;return frame;}
        const auto v=later_v(outer,binary.size(),status_.side,tuning.inner_v_prominence,
            status_.stage==RingPatchStage::Inside?cv::Point(-1,-1):last_v_,tuning.inner_track_step);
        f.inner_v=v;
    }
    const auto stage=status_.stage;
    const cv::Point normalized_p(f.p.x<0?-1:status_.side==RingSide::Left?f.p.x:binary.cols-1-f.p.x,f.p.y);
    const bool stable_p=first_p_.x<0 || (normalized_p.x>=0 &&
        std::max(std::abs(normalized_p.x-first_p_.x),std::abs(normalized_p.y-first_p_.y))<=tuning.p_track_step*scale);
    if(stage==RingPatchStage::Discover || stage==RingPatchStage::FirstSeen) {
        if(f.a.x>=0 && !f.a_held)first_a_=f.a;
        first_p_=normalized_p; // 只保留当前实际P；失去黑岛身份立即释放搜索窗。
    }
    const cv::Point v=stage==RingPatchStage::InitialEntry?f.entry_v:
        stage==RingPatchStage::InnerExit?f.inner_v:stage==RingPatchStage::Leaving?f.outer_v:cv::Point(-1,-1);
    int move=0,step=0;
    if(stage==RingPatchStage::InitialEntry) {move=tuning.entry_move;step=tuning.entry_track_step;}
    else if(stage==RingPatchStage::InnerExit) {move=tuning.inner_move;step=tuning.inner_track_step;}
    else if(stage==RingPatchStage::Leaving) {move=tuning.outer_move;step=tuning.outer_track_step;}
    if(v.x>=0) {
        last_v_=v;if(initial_v_.x<0)initial_v_=v;
        if(std::max(std::abs(v.x-initial_v_.x),std::abs(v.y-initial_v_.y))>=move*scale)v_moved_=true;
    }
    const auto departed=[&]() {
        return v.x<0 && last_v_.x>=0 && v_moved_ &&
            (last_v_.x<=step*scale || last_v_.x>=binary.cols-1-step*scale ||
             last_v_.y<=top+step*scale || last_v_.y>=start.y-step*scale);
    };
    frame.v_departing=departed();
    bool event=false;
    switch(stage) {
    case RingPatchStage::Discover:
        // 已确认环岛后，可靠的远处黑岛/外直边也累计连续证据；仍不锁定或回显远处P。
        // 到近端才开始计时会让高速下仅出现一帧的合格AP错过交接。
        event=f.a.x>=0 && !f.a_held &&
            (identified(ap) || ap.reason==RingAPReason::Approach) && stable_p;break;
    case RingPatchStage::FirstSeen:
        // a_held仅表示本帧没找到A；每帧重查，A重新可见就取消入环确认。
        event=f.a_held && f.entry_v.x>=0;break;
    case RingPatchStage::InitialEntry:case RingPatchStage::InnerExit:event=departed();break;
    case RingPatchStage::Inside:event=f.inner_v.x>=0;break;
    case RingPatchStage::Leaving:event=departed();break;
    case RingPatchStage::Normal:break;
    }
    const bool change=!frame.transitioned && confirm(event,status_.side,static_cast<unsigned>(stage)) &&
        // 累计证据不等于提前补线：必须本帧A到门槛、P合格，才进入AP阶段。
        (stage!=RingPatchStage::Discover || (f.a.y>=tuning.a_near_y*scale && identified(ap)));
    if(change) {
        frame.v_departing=false;
        const auto next=stage==RingPatchStage::Leaving?RingPatchStage::Normal:
            static_cast<RingPatchStage>(static_cast<unsigned>(stage)+1);
        advance(next);frame.transitioned=true;
        if(next==RingPatchStage::InitialEntry) {
            first_a_=first_p_={-1,-1};f.a=f.p={-1,-1};f.a_held=false;
            last_v_=initial_v_=f.entry_v;
        } else if(next==RingPatchStage::InnerExit)last_v_=initial_v_=f.inner_v;
        else if(next==RingPatchStage::Inside || next==RingPatchStage::Leaving || next==RingPatchStage::Normal)f={};
    }
    if(status_.stage==RingPatchStage::Discover)f.p={-1,-1}; // 待确认P不作为已锁定点回显或补线。
    frame.status=status_;frame.features=f;
    frame.discovery_by_runs=discovery_by_runs_ && status_.stage==RingPatchStage::Discover;
    if(status_.stage==RingPatchStage::Normal || status_.stage==RingPatchStage::Discover || status_.stage==RingPatchStage::Inside) {
        frame.reason=RingFrameReason::Ordinary;return frame;
    }
    if(status_.stage==RingPatchStage::FirstSeen && ap.reason==RingAPReason::Ready) {
        frame.patch=std::move(ap.patch);frame.reason=RingFrameReason::Ready;return frame;
    }
    if((status_.stage==RingPatchStage::FirstSeen || status_.stage==RingPatchStage::InitialEntry) &&
        (ap.reason==RingAPReason::OuterMissing || ap.reason==RingAPReason::OuterCurved)) {
        frame.reason=RingFrameReason::UntrustedBorder;return frame;
    }
    frame.patch=make_ring_patch(status_,f,start,binary.size(),top);
    frame.reason=frame.patch.reason==RingPatchReason::Ready?RingFrameReason::Ready:RingFrameReason::MissingFeature;
    return frame;
}
}
