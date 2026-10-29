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
    status_={RingPatchStage::Discover,side};confirming_=false;
    first_a_=first_p_=last_v_=initial_v_=exit_p_={-1,-1};
    first_a_held_=v_moved_=exit_seen_=false;return true;
}
bool RingPatchMachine::advance(RingPatchStage next)
{
    if(status_.stage==RingPatchStage::Normal)return false;
    const auto expected=status_.stage==RingPatchStage::Leaving?RingPatchStage::Normal:
        static_cast<RingPatchStage>(static_cast<unsigned>(status_.stage)+1);
    if(next!=expected)return false;
    status_.stage=next;confirming_=false;
    last_v_=initial_v_={-1,-1};v_moved_=false;
    if(next!=RingPatchStage::FirstSeen) {first_a_=first_p_={-1,-1};first_a_held_=false;}
    if(next!=RingPatchStage::Leaving)exit_p_={-1,-1};
    exit_seen_=false;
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
        from=f.inner_v;to=cv::Point(left?0:size.width-1,30*(size.width/160));patch.boundary=outer;break;
    case RingPatchStage::Leaving:
        from=f.p;to=f.outer_v;patch.boundary=status.side;break;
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
    default: return "BAD_INPUT";
    }
}

static RingAPResult locate_ring_points(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const RingPatchStatus& status, int top_y,
    bool points_only=false, const RingPatchTuning& tuning = {},
    cv::Point previous_a={-1,-1}, cv::Point previous_p={-1,-1}, bool inferred_boundary=false, bool hold_a=false,
    cv::Point previous_v={-1,-1})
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
    const bool first=status.stage==RingPatchStage::FirstSeen;
    const bool entry=status.stage==RingPatchStage::InitialEntry;
    const int search=(entry?tuning.entry_track_step:12)*scale;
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
    const bool following=first && previous_a.x>=0 && previous_p.x>=0;
    cv::Point from(side==RingSide::Left?start.right_x:start.left_x,start.y);
    if(first && hold_a)
    {
        from=previous_a;result.features.a=previous_a;result.features.a_held=true;
    }
    else if (first)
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
        if (!following && y>from.y-5*scale) continue;
        int x=r;
        while (x>=0 && white(x,y)) --x;
        if (x<5*scale || r-x<6*scale || pixel(x,y)!=kRoadBlack) continue;
        int end=x;
        while (end>=0 && pixel(end,y)==kRoadBlack) --end;
        px[y]=x+1; black_width[y]=x-end;
    }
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
        // 小窗限位后取同一支路最下端，同行取外侧；最近点会粘在倾斜边缘的台阶上。
        for(int y=y1;y>=y0 && !found;--y)for(int x=x1;x>=x0;--x)
        {
            if(!white(x,y) || pixel(x-1,y)!=kRoadBlack || !upper_support(x-1,y))continue;
            bool below=true;
            for(int dy=1;dy<=2*scale && below;++dy)for(int dx=-3*scale;dx<=scale;++dx)
                if(!white(x+dx,y+dy)) {below=false;break;}
            // 闭合小黑块不能冒充该V；沿本帧黑轮廓核验连到内侧画框，固定步数保护。
            if(below && enclosed(x-1,y,false,true))
            {result.features.entry_v={cx(x),y};found=true;break;}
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
    const bool local_p=following && observed_border_size(outer)<8u*scale &&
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
    // 阶段3只找入环V，不再运行P候选/黑岛闭合检查。
    const int p_bottom=following?start.y-gap:from.y-8*scale;
    // 初见须封闭且突出；确认后沿局部凸缘追踪同一P，容许岛边变平或离开裁剪区。
    // 追踪窗口限制每帧位移及反向跳变；当前P缺失时不返回旧P。
    for (int y=p_bottom; !entry && y>=top_y+gap; --y)
    {
        if(px[y]<0 || px[y-gap]<0 || px[y+gap]<0 || black_width[y]<tuning.island_width*scale)continue;
        if(following) {
            if(px[y]<std::max(px[y-gap],px[y+gap]) || px[y]<=std::min(px[y-gap],px[y+gap]) ||
                px[y]<previous_p.x-tuning.p_track_step*scale ||
                px[y]>previous_p.x+std::min(tuning.p_track_step*scale,support) ||
                y<previous_p.y-std::min(tuning.p_track_step*scale,2*gap) ||
                y>previous_p.y+tuning.p_track_step*scale)continue;
            // 仍取本帧黑岛凸点；相对最后实际P限位，允许连续小幅纠偏。
            if((py<0 || px[y]>px[py]) && (!local_p || enclosed(px[y]-1,y,true)))py=y;
        } else if(px[y]-std::max(px[y-gap],px[y+gap])>=tuning.p_prominence*scale &&
            (py<0 || px[y]>px[py]) && enclosed(px[y]-1,y)) py=y;
    }
    result.reason=RingAPReason::NoP;
    if (py>=0) result.features.p={cx(px[py]),py};
    if (points_only || entry || following)
    {
        if(!points_only && first) {
            // 首次交接也接受细尖端/较长支路；沿已有行索引找，不另扫整图。
            const int bottom=first?std::min(start.y-support,result.features.p.y-2*support):start.y-support;
            for(int y=bottom;y>=top_y+2*scale;--y) {
                const int x=px[y];
                if(x<3*scale || x>binary.cols-1-scale ||
                    (first && x<cx(result.features.p.x)+support) ||
                    !upper_support(x-1,y))continue;
                bool below=true;
                for(int dy=1;dy<=2*scale && below;++dy)for(int dx=-3*scale;dx<=scale;++dx)
                    if(!white(x+dx,y+dy)) {below=false;break;}
                if(below && enclosed(x-1,y,false,true))
                {result.features.entry_v={cx(x),y};break;}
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
    const int target_y=entry?result.features.entry_v.y:py;
    result.reason=entry?RingAPReason::NoV:RingAPReason::NoP;
    if (target_y<0) return result;
    if(local_p) {
        result.patch=make_ring_patch(status,result.features,start,binary.size(),top_y);
        result.reason=result.patch.reason==RingPatchReason::Ready?RingAPReason::Ready:RingAPReason::NoP;
        return result;
    }
    // 外侧必须有完整同行支持且近似直线；单帧A/P不是自动确认环岛的充分条件。
    double sy=0,sx=0,syy=0,sxy=0;
    for (int y=target_y; y<=start.y; ++y)
    {
        if (outside[y]<0) { result.reason=RingAPReason::OuterMissing; return result; }
        sy+=y; sx+=outside[y]; syy+=double(y)*y; sxy+=double(y)*outside[y];
    }
    const int count=start.y-target_y+1;
    const double slope=(count*sxy-sy*sx)/(count*syy-sy*sy), intercept=(sx-slope*sy)/count;
    for (int y=target_y; y<=start.y; ++y)
        if (std::abs(outside[y]-(slope*y+intercept))>tuning.outer_tolerance*scale)
        { result.reason=RingAPReason::OuterCurved; return result; }
    auto patch=make_ring_patch(status,result.features,start,binary.size(),top_y);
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
    if (status.stage!=RingPatchStage::InitialEntry) return {};
    return locate_ring_points(binary,start,left,right,status,top_y,false,tuning,{-1,-1},{-1,-1},true,false,previous_v);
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
cv::Point later_p(const cv::Mat& image,const BorderTrace& outside,RingSide side,
    cv::Point v,cv::Point previous,int track_step,int top,int bottom,bool& known)
{
    if(v.x<0)return {-1,-1};
    const int scale=image.cols/160,gap=8*scale;
    const auto x=[&](int canonical) {return side==RingSide::Left?canonical:image.cols-1-canonical;};
    const auto pixel=[&](int col,int row) {
        // 类型/尺寸由update检查；内循环仍逐点检查坐标和0/255，避免反复校验Mat。
        if(col<0 || col>=image.cols || row<top || row>bottom) {known=false;return kRoadInvalid;}
        const int value=image.ptr<unsigned char>(row)[x(col)];
        if(value==kRoadBlack || value==kRoadWhite)return value;
        known=false;return kRoadInvalid;
    };
    std::array<int,240> right,px;right.fill(-1);px.fill(-1);
    for(std::size_t i=0;i<observed_border_size(outside);++i) {
        const auto p=outside.points[i];
        if(p.y>=top && p.y<=bottom && right[p.y]<0)right[p.y]=x(p.x);
    }
    for(int y=top;y<=bottom;++y) {
        int r=right[y];if(r<0 || pixel(r,y)!=kRoadWhite)continue;
        while(r>=0 && pixel(r,y)==kRoadWhite)--r;
        if(r>=0 && pixel(r,y)==kRoadBlack)px[y]=r+1;
    }
    int best=-1,first=-1,last=-1;
    for(int y=std::max(top+gap,v.y+6*scale);y<=bottom-gap;++y) {
        const int p=px[y];
        if(p<0 || px[y-gap]<0 || px[y+gap]<0 ||
            p-px[y-gap]<scale || p-px[y+gap]<scale ||
            std::max(p-px[y-gap],p-px[y+gap])<2*scale || vehicle_occluded(x(p),y,image.size()))continue;
        if(previous.x>=0 && std::max(std::abs(x(p)-previous.x),std::abs(y-previous.y))>track_step*scale)continue;
        if(p>best) {best=p;first=last=y;}
        else if(p==best && y==last+1)last=y;
    }
    if(best<0)return {-1,-1};
    return {x(best),(first+last)/2};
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
        confirming_=v_moved_=exit_seen_=first_a_held_=false;
        first_a_=first_p_=last_v_=initial_v_=exit_p_={-1,-1};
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
        auto l=locate_ring_ap(binary,start,left,right,RingSide::Left,top,tuning);
        auto r=locate_ring_ap(binary,start,left,right,RingSide::Right,top,tuning);
        if(l.reason==RingAPReason::BadInput || r.reason==RingAPReason::BadInput) {confirming_=false;return frame;}
        const bool lc=identified(l),rc=identified(r);
        if(lc==rc) {confirming_=false;frame.reason=lc?RingFrameReason::Ambiguous:RingFrameReason::Ordinary;return frame;}
        const auto side=lc?RingSide::Left:RingSide::Right;
        ap=lc?std::move(l):std::move(r);
        if(!confirm(true,side,1)) {frame.reason=RingFrameReason::Ordinary;return frame;}
        this->start(side);frame.transitioned=true;f=ap.features;
    } else if(status_.stage==RingPatchStage::Discover || status_.stage==RingPatchStage::FirstSeen) {
        ap=locate_ring_points(binary,start,left,right,{RingPatchStage::FirstSeen,status_.side},top,false,tuning,
            first_a_,first_p_,true,first_a_held_);
        if(ap.reason==RingAPReason::BadInput) {confirming_=false;return frame;}
        f=ap.features;
    } else if(status_.stage==RingPatchStage::InitialEntry) {
        ap=locate_ring_entry(binary,start,left,right,status_,top,tuning,last_v_);
        if(ap.reason==RingAPReason::BadInput) {confirming_=false;return frame;}
        f=ap.features;
    } else {
        const auto& outer=status_.side==RingSide::Left?right:left;
        if(!known_border(binary,outer,top,start.y)) {confirming_=false;return frame;}
        const int step=status_.stage==RingPatchStage::Leaving?tuning.outer_track_step:tuning.inner_track_step;
        const auto v=later_v(outer,binary.size(),status_.side,tuning.inner_v_prominence,
            status_.stage==RingPatchStage::Inside?cv::Point(-1,-1):last_v_,step);
        if(status_.stage==RingPatchStage::Inside || status_.stage==RingPatchStage::InnerExit)f.inner_v=v;
        else {
            f.outer_v=v;bool known=true;
            const auto p=later_p(binary,outer,status_.side,v,exit_p_,tuning.exit_p_track_step,top,start.y,known);
            if(!known) {confirming_=false;return frame;}
            if(p.x>=0)exit_p_=p;
            if(exit_p_.x>=0) {f.p=exit_p_;f.p_held=p.x<0;}
            if(v.x>=0 && p.x>=0)exit_seen_=true;
        }
    }
    const auto stage=status_.stage;
    if(stage==RingPatchStage::Discover || stage==RingPatchStage::FirstSeen) {
        if(f.a.x>=0 && !f.a_held)first_a_=f.a;
        if(f.a_held)first_a_held_=true;
        if(f.p.x>=0)first_p_={status_.side==RingSide::Left?f.p.x:binary.cols-1-f.p.x,f.p.y};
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
    bool event=false;
    switch(stage) {
    case RingPatchStage::Discover: event=status_.side==RingSide::Left && identified(ap);break;
    case RingPatchStage::FirstSeen:
        event=f.p.x>=0 && f.entry_v.x>=0 &&
            (f.p.y>=start.y-tuning.p_exit_margin*scale || f.entry_v.y>=top+20*scale);break;
    case RingPatchStage::InitialEntry:case RingPatchStage::InnerExit:event=departed();break;
    case RingPatchStage::Inside:event=f.inner_v.x>=0;break;
    case RingPatchStage::Leaving:event=exit_seen_ && departed();break;
    case RingPatchStage::Normal:break;
    }
    const bool change=!frame.transitioned && (stage==RingPatchStage::Discover?event:
        confirm(event,status_.side,static_cast<unsigned>(stage)));
    if(change) {
        const auto next=stage==RingPatchStage::Leaving?RingPatchStage::Normal:
            static_cast<RingPatchStage>(static_cast<unsigned>(stage)+1);
        advance(next);frame.transitioned=true;
        if(next==RingPatchStage::InitialEntry) {
            first_a_=first_p_={-1,-1};f.a=f.p={-1,-1};f.a_held=false;
            last_v_=initial_v_=f.entry_v;
        } else if(next==RingPatchStage::InnerExit)last_v_=initial_v_=f.inner_v;
        else if(next==RingPatchStage::Inside || next==RingPatchStage::Leaving || next==RingPatchStage::Normal)f={};
    }
    frame.status=status_;frame.features=f;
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
