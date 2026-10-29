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
    if (status_.stage != RingPatchStage::Normal ||
        (side != RingSide::Left && side != RingSide::Right)) return false;
    status_.stage = RingPatchStage::FirstSeen;
    status_.side = side;
    first_a_=first_p_={-1,-1};first_a_held_=false;
    entry_v_={-1,-1};
    return true;
}

bool RingPatchMachine::advance(RingPatchStage next)
{
    if (status_.stage == RingPatchStage::Normal) return false;
    const auto expected = status_.stage == RingPatchStage::Leaving ? RingPatchStage::Normal :
        static_cast<RingPatchStage>(static_cast<unsigned>(status_.stage) + 1);
    if (next != expected) return false;
    status_.stage = next;
    if(next!=RingPatchStage::FirstSeen) {first_a_=first_p_={-1,-1};first_a_held_=false;}
    if(next!=RingPatchStage::InitialEntry)entry_v_={-1,-1};
    if (next == RingPatchStage::Normal) status_.side = RingSide::None;
    return true;
}

RingPatch make_ring_patch(const RingPatchStatus& status, const RingPatchFeatures& f,
    const StartLine& start, cv::Size size, int top_y)
{
    RingPatch patch;
    const bool normal = status.stage == RingPatchStage::Normal;
    if (!supported_image_size(size) || !start.valid || top_y < 0 || start.y >= size.height ||
        top_y >= start.y || start.left_x < 0 || start.left_x >= start.right_x || start.right_x >= size.width ||
        static_cast<unsigned>(status.stage) > 7 ||
        (normal ? status.side != RingSide::None :
            status.side != RingSide::Left && status.side != RingSide::Right)) return patch;
    const bool left = status.side == RingSide::Left;
    const RingSide inner = status.side, outer = left ? RingSide::Right : RingSide::Left;
    const cv::Point inner_near(left ? 0 : size.width - 1, start.y);
    const cv::Point inner_far(inner_near.x, top_y);
    cv::Point2f from, to;
    switch (status.stage)
    {
    case RingPatchStage::FirstSeen: // 图1.6：A→P，补内侧。
        from = f.a; to = f.p; patch.boundary = inner;
        break;
    case RingPatchStage::InitialEntry: // 外侧起扫点与ROI外侧下角的中点→当前内V。
        from = {left ? (start.right_x+size.width-1)*.5f : start.left_x*.5f, float(start.y)};
        to = f.inner_v; patch.boundary = outer;
        break;
    case RingPatchStage::FirstExit: // 图1.8/1.9：外侧实测近端→内侧V，补外侧。
        from = cv::Point(left ? start.right_x : start.left_x, start.y);
        to = f.inner_v; patch.boundary = outer;
        break;
    case RingPatchStage::EntryTurn: // 本帧外侧实测起点→外侧V；画框角不一定在白路内。
        from = cv::Point(left ? start.right_x : start.left_x, start.y);
        to = f.outer_v; patch.boundary = outer;
        break;
    case RingPatchStage::Inside: // 图1.11～1.13：无断裂不补；有断裂时补外侧至内侧远角。
        if (f.outer_break == cv::Point(-1, -1)) { patch.reason = RingPatchReason::NoPatch; return patch; }
        from = f.outer_break; to = inner_far; patch.boundary = outer;
        break;
    case RingPatchStage::Leaving: // 最新要求：左环跟右边，右环跟左边；不用固定画框近角。
        from = cv::Point(left ? start.right_x : start.left_x, start.y);
        to = f.outer_v.x>=0 ? f.outer_v : f.outer_break; patch.boundary = outer;
        break;
    case RingPatchStage::ExitApproach: // 右V尚在时切掉右上支路，连接本帧左上白色出口。
        from = f.outer_v.x>=0 ? f.outer_v : f.outer_break;
        if (from.x<0) { patch.reason=RingPatchReason::NoPatch;return patch; }
        to=f.exit_anchor;patch.boundary=outer;
        break;
    case RingPatchStage::Normal:
        patch.reason = RingPatchReason::NoPatch;
        return patch;
    }
    const auto inside = [&](cv::Point2f p) {
        return p.x >= 0 && p.x < size.width && p.y >= top_y && p.y <= start.y;
    };
    if (!inside(from) || !inside(to))
    {
        patch.reason = RingPatchReason::MissingFeature;
        patch.boundary = RingSide::None;
        return patch;
    }
    if (from.y == to.y)
    {
        if(status.stage!=RingPatchStage::FirstSeen) {patch.boundary=RingSide::None;return patch;}
        const int step=to.x>=from.x?1:-1;
        for(int x=from.x;;x+=step) {patch.points.emplace_back(x,from.y);if(x==to.x)break;}
        patch.reason=RingPatchReason::Ready;return patch;
    }
    if (from.y < to.y) std::swap(from, to);
    patch.points.reserve(static_cast<std::size_t>(from.y - to.y + 1));
    for (int y = from.y; y >= to.y; --y)
    {
        // x(y)插值，避免参考文本中k=dx/dy与b=y-kx混用；只生成有限两点间的线段。
        const float t = float(from.y - y) / (from.y - to.y);
        patch.points.emplace_back(from.x + t * (to.x - from.x), y);
    }
    patch.reason = RingPatchReason::Ready;
    return patch;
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
    const int scale=binary.cols/160, support=4*scale, search=12*scale;
    const bool first=status.stage==RingPatchStage::FirstSeen;
    const bool entry=status.stage==RingPatchStage::InitialEntry;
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
            {result.features.inner_v={cx(x),y};found=true;break;}
        }
        result.reason=RingAPReason::NoV;
        if(unknown_support) {result.reason=RingAPReason::BadInput;return result;}
        if(!found)return result;
        result.patch=make_ring_patch(status,result.features,start,binary.size(),top_y);
        result.reason=result.patch.reason==RingPatchReason::Ready?RingAPReason::Ready:RingAPReason::NoV;
        return result;
    }
    const int gap=3*scale;
    // 起扫处1像素尖刺可能使外边界立即折回。已确认阶段1时，仅在旧P附近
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
    // 状态2只找V，不再运行P候选/黑岛闭合检查。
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
                {result.features.inner_v={cx(x),y};break;}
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
            if (attached) { result.features.inner_v={cx(px[y]),y};break; }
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
    const int target_y=entry?result.features.inner_v.y:py;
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

void RingPatchMachine::reset()
{
    *this=RingPatchMachine{};
}

RingPatchFrame RingPatchMachine::update(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, std::uint64_t now, int top_y,
    const RingPatchTuning& tuning)
{
    RingPatchFrame frame;frame.status=status_;
    if (binary.type()!=CV_8UC1 || !supported_image_size(binary.size()) || !start.valid ||
        top_y<0 || top_y>=start.y || start.y>=binary.rows || start.left_x<0 ||
        start.left_x>=start.right_x || start.right_x>=binary.cols ||
        left.points.empty() || right.points.empty() ||
        left.points.size()>2401 || right.points.size()>2401 ||
        left.stop_reason==BorderStopReason::InvalidSeed || right.stop_reason==BorderStopReason::InvalidSeed ||
        left.points.front()!=cv::Point(start.left_x,start.y) || right.points.front()!=cv::Point(start.right_x,start.y) ||
        (timed_ && now<=last_ms_)) { confirming_=false;return frame; }
    if (timed_ && now-last_ms_>500)
    {
        // 断流不等于V消失：清掉时序证据、保留阶段；必须重新观测后才能继续。
        confirming_=saw_inner_=inner_progress_=saw_outer_near_=outer_progress_=exit_progress_=false;
        entry_start_v_={-1,-1};entry_outer_y_=-1;
        first_a_=first_p_={-1,-1};first_a_held_=false;
        entry_v_={-1,-1};
    }
    timed_=true;last_ms_=now;
    const int scale=binary.cols/160;
    const auto confirm=[&](bool condition,RingSide side) {
        if (!condition) { confirming_=false;return false; }
        if (!confirming_ || confirming_side_!=side)
        { confirming_=true;confirming_side_=side;confirm_ms_=now;return false; }
        const auto stage=static_cast<unsigned>(status_.stage);
        return now-confirm_ms_>=static_cast<unsigned>(tuning.confirm_ms[stage?stage:1]);
    };
    RingAPResult ap;
    if (status_.stage==RingPatchStage::Normal)
    {
        auto l=locate_ring_ap(binary,start,left,right,RingSide::Left,top_y,tuning);
        auto r=locate_ring_ap(binary,start,left,right,RingSide::Right,top_y,tuning);
        if (l.reason==RingAPReason::BadInput || r.reason==RingAPReason::BadInput)
        { confirming_=false;return frame; }
        // AP身份及外侧连续/直线检查已通过后，补线穿黑只拒绝补线，不抹掉识别证据。
        // 录屏/像素取整会让AP有限线段触黑；阶段确认不能依赖该段恰好可用。
        const auto identified=[](const RingAPResult& p) {
            return p.reason==RingAPReason::Ready || p.reason==RingAPReason::PatchBlocked;
        };
        const bool lc=identified(l), rc=identified(r);
        if (lc==rc)
        {
            confirming_=false;
            frame.reason=lc?RingFrameReason::Ambiguous:RingFrameReason::Ordinary;
            return frame;
        }
        const auto side=lc?RingSide::Left:RingSide::Right;
        ap=lc?std::move(l):std::move(r);
        if (!confirm(true,side)) { frame.reason=RingFrameReason::Ordinary;return frame; }
        this->start(side);confirming_=false;
        saw_inner_=inner_progress_=saw_outer_near_=outer_progress_=exit_progress_=false;
        entry_start_v_={-1,-1};entry_outer_y_=-1;
        frame.transitioned=true;
    }
    else if (status_.stage==RingPatchStage::FirstSeen)
        ap=locate_ring_points(binary,start,left,right,status_,top_y,false,tuning,first_a_,first_p_,true,first_a_held_);
    else if(status_.stage==RingPatchStage::InitialEntry)
        ap=locate_ring_entry(binary,start,left,right,status_,top_y,tuning,entry_v_);
    if ((status_.stage==RingPatchStage::FirstSeen || status_.stage==RingPatchStage::InitialEntry) && ap.reason==RingAPReason::BadInput)
    { confirming_=false;return frame; }
    RingPatchFeatures f;
    if (status_.stage==RingPatchStage::FirstSeen || status_.stage==RingPatchStage::InitialEntry)
    {
        f=ap.features;
        if(status_.stage==RingPatchStage::FirstSeen) {
            if(f.a.x>=0 && !f.a_held) first_a_=f.a;
            if(f.a_held)first_a_held_=true;
            if(f.p.x>=0) first_p_={status_.side==RingSide::Left?f.p.x:binary.cols-1-f.p.x,f.p.y};
        }
    }
    else
    {
        const auto points=locate_ring_points(binary,start,left,right,{RingPatchStage::InitialEntry,status_.side},top_y,true,tuning);
        if (points.reason==RingAPReason::BadInput) return frame;
        f=points.features;
    }

    // V与断裂不能仅凭“靠近”互换：断裂候选还要有真实轮廓的向外折返支持。
    const auto break_point=[&](const BorderTrace& border,bool left_side) {
        const int support=6*scale;
        const int count=static_cast<int>(observed_border_size(border));
        for (int i=support;i+support<count;++i)
        {
            const auto p=border.points[i], a=border.points[i-support], b=border.points[i+support];
            const int sign=left_side?1:-1;
            if (a.y-p.y>=3*scale && (p.x-a.x)*sign>=2*scale &&
                (p.x-b.x)*sign>=3*scale && b.y>=p.y-3*scale && p.y>=top_y+8*scale) return p;
        }
        return cv::Point(-1,-1);
    };
    const bool ring_left=status_.side==RingSide::Left;
    f.inner_break=break_point(ring_left?left:right,ring_left);
    f.outer_break=break_point(ring_left?right:left,!ring_left);
    // 回绕到画框后重新观测到的V，其同行白段突变可提供内侧断裂候选；不使用画框段本身。
    if (f.inner_break.x<0 && f.inner_v.x>=0) f.inner_break=f.inner_v;
    if (f.outer_break.x<0 && f.outer_v.x>=0 && f.outer_v.y>=top_y+12*scale) f.outer_break=f.outer_v;
    const bool iv=f.inner_v.x>=0;
    const bool ov=f.outer_v.x>=0 && f.outer_v.y>=top_y+12*scale;
    if (iv)
    {
        saw_inner_=true;inner_ms_=now;
        if (status_.stage==RingPatchStage::InitialEntry)
        {
            entry_v_=f.inner_v;
            if (entry_start_v_.x<0) entry_start_v_=f.inner_v;
            if (std::max(std::abs(f.inner_v.x-entry_start_v_.x),std::abs(f.inner_v.y-entry_start_v_.y))>=tuning.entry_move*scale)
                inner_progress_=true;
        }
    }
    if (status_.stage==RingPatchStage::FirstExit && f.outer_v.y>=top_y+2*scale)
    {
        // 首次出口的外V仍在远端，不能套用环内的近端门限。
        // 必须观察同侧角点向下移动；短暂漏检不抹去已观测的位移。
        if (entry_outer_y_<0) entry_outer_y_=f.outer_v.y;
        if (f.outer_v.y>=entry_outer_y_+tuning.first_exit_move*scale) outer_progress_=true;
        outer_ms_=now;
    }
    // 同一个外侧角点先向近端移动，再经过起扫区域；不能用另一侧V重现来触发出环。
    // 记录阶段内的位移证据，暂停图像不会仅因计时而走完多个状态。
    if (status_.stage==RingPatchStage::Inside && ov)
    {
        outer_ms_=now;
        if (entry_outer_y_<0) entry_outer_y_=f.outer_v.y;
        if (f.outer_v.y>=entry_outer_y_+tuning.inside_move*scale)
            outer_progress_=true;
    }
    const auto min_y=[&](const BorderTrace& border) {
        int min_y=start.y;
        for (std::size_t i=0;i<observed_border_size(border);++i) min_y=std::min(min_y,border.points[i].y);
        return min_y;
    };
    const auto reaches=[&](const BorderTrace& border) {
        return observed_border_size(border)>=8u*scale && min_y(border)<=start.y-27*scale;
    };
    const auto leave_reaches=[&](const BorderTrace& border) {
        return observed_border_size(border)>=8u*scale && min_y(border)<=start.y-tuning.leave_reach*scale;
    };
    const bool recovered=leave_reaches(left) && leave_reaches(right);
    const auto& outer=ring_left?right:left;
    const auto& inner=ring_left?left:right;
    const int outer_seed=ring_left?start.right_x:binary.cols-1-start.left_x;
    if (status_.stage==RingPatchStage::EntryTurn && outer_seed>=binary.cols-1-tuning.turn_frame*scale)
        saw_outer_near_=true;
    if (status_.stage==RingPatchStage::EntryTurn && ov)
    {
        // 较小转弯也可能不触画框：须实际看到角点继续向近端移动。
        if (entry_outer_y_<0) entry_outer_y_=f.outer_v.y;
        if (f.outer_v.y>=entry_outer_y_+tuning.turn_move*scale && f.outer_v.y>=start.y-tuning.turn_near*scale)
            saw_outer_near_=true;
    }
    // 第6阶段先看到外侧角点经过近端，再等外边界恢复至第二次出口。
    // 近端角点本身不是第7阶段；断流时上述公共入口会清除此证据。
    if (status_.stage==RingPatchStage::ExitApproach &&
        (f.outer_break.y>=start.y-tuning.exit_near*scale ||
         (observed_border_size(outer)>=8u*scale && min_y(outer)>=start.y-14*scale)))
        exit_progress_=true;
    bool inner_fold=false;
    if (status_.stage==RingPatchStage::Leaving)
    {
        // 最后路口的凸折仍在实测内边界上时，双边够长也不等于已离环。
        const int support=8*scale, sign=ring_left?1:-1;
        for (std::size_t i=support;i+support<observed_border_size(inner);++i)
        {
            const auto a=inner.points[i-support], p=inner.points[i], b=inner.points[i+support];
            if (a.y-p.y>=3*scale && p.y-b.y>=3*scale &&
                (p.x-a.x)*sign>=3*scale && (p.x-b.x)*sign>=3*scale)
            { inner_fold=true;break; }
        }
    }
    bool event=false;
    switch (status_.stage)
    {
    case RingPatchStage::FirstSeen:
        // P已近端，或上方V已完整露出支持窗口；后者避免斜入时只用P的Y阈值而迟交接。
        event=f.p.x>=0 && f.inner_v.x>=0 &&
            (f.p.y>=start.y-tuning.p_exit_margin*scale || f.inner_v.y>=top_y+20*scale);
        break;
    case RingPatchStage::InitialEntry:
        // 同一V先到有效边缘，随后在连续有效帧里消失；短漏检、暂停、断流不代替离场。
        // 边缘带覆盖局部追踪的12像素最大步长，避免帧间越过6像素窄带后永久卡住。
        event=!iv && inner_progress_ && entry_v_.x>=0 &&
            (entry_v_.y>=start.y-12*scale || entry_v_.y<=top_y+12*scale ||
             entry_v_.x<=12*scale || entry_v_.x>=binary.cols-1-12*scale);
        break;
    case RingPatchStage::FirstExit: event=!iv && outer_progress_ && now-outer_ms_<=250;break;
    case RingPatchStage::EntryTurn:
        // 外侧经过画框再恢复，或角点已近移；内侧此时退到近端。
        event=saw_outer_near_ && outer_seed<=binary.cols-1-tuning.turn_recover*scale &&
            min_y(inner)>=start.y-tuning.turn_inner*scale && reaches(outer);
        break;
    case RingPatchStage::Inside: event=outer_progress_ && now-outer_ms_<=250;break;
    case RingPatchStage::ExitApproach:
        event=exit_progress_ && !ov && f.outer_break.x<0 && reaches(outer) &&
            outer_seed<=binary.cols-1-tuning.exit_recover*scale;
        break;
    case RingPatchStage::Leaving:
        event=!iv && f.inner_break.x<0 && !inner_fold && saw_inner_ &&
            now-inner_ms_>=static_cast<unsigned>(tuning.leave_clear_ms) && recovered;
        break;
    case RingPatchStage::Normal: break;
    }
    if (!frame.transitioned && confirm(event,status_.side))
    {
        const auto next=status_.stage==RingPatchStage::Leaving?RingPatchStage::Normal:
            static_cast<RingPatchStage>(static_cast<unsigned>(status_.stage)+1);
        advance(next);confirming_=false;frame.transitioned=true;
        if (next==RingPatchStage::InitialEntry)
        {
            // 交接事件已要求本帧有上方V，直接复用，不拿P替代或重复定位。
            f.a=f.p={-1,-1};f.a_held=false;
            entry_v_=f.inner_v;
            entry_start_v_=f.inner_v;inner_progress_=false;
        }
        if (next==RingPatchStage::FirstExit) { entry_outer_y_=-1;outer_progress_=false; }
        if (next==RingPatchStage::EntryTurn)
        {
            saw_outer_near_=false;
            entry_outer_y_=f.outer_v.x>=0?f.outer_v.y:f.outer_break.y;
        }
        if (next==RingPatchStage::Inside)
        { entry_outer_y_=f.outer_v.y;outer_progress_=exit_progress_=false; }
        if (next==RingPatchStage::ExitApproach) exit_progress_=false;
        if (next==RingPatchStage::Leaving) { saw_inner_=iv;inner_ms_=now; }
        if (next==RingPatchStage::Normal)
        { saw_inner_=inner_progress_=saw_outer_near_=outer_progress_=exit_progress_=false;entry_outer_y_=-1; }
    }
    if (status_.stage==RingPatchStage::Leaving)
    {
        if (f.outer_v.y<start.y-26*scale) f.outer_v={-1,-1};
        if (f.outer_break.y<start.y-26*scale) f.outer_break={-1,-1};
    }
    if (status_.stage==RingPatchStage::ExitApproach)
    {
        const auto v=f.outer_v.x>=0?f.outer_v:f.outer_break;
        const int x=ring_left?0:binary.cols-1, direction=ring_left?1:-1;
        for(int y=top_y+1;v.x>=0 && y<=v.y-8*scale;++y)
        {
            if (road_pixel_at(binary,x,y-1)!=kRoadBlack) continue;
            bool supported=true;
            // 排除左上细白条：入口须有局部白路支持，不能只靠端点为白。
            for(int dy=0;dy<tuning.outlet_support*scale && supported;++dy)
                for(int dx=0;dx<tuning.outlet_support*scale;++dx)
                    if(road_pixel_at(binary,x+direction*dx,y+dy)!=kRoadWhite)
                    {supported=false;break;}
            if(!supported) continue;
            auto candidate=f;candidate.exit_anchor={x,y};
            const auto bridge=make_ring_patch(status_,candidate,start,binary.size(),top_y);
            if(bridge.reason==RingPatchReason::Ready &&
                blocked_patch_pixel(binary,bridge,status_.side)==cv::Point(-1,-1))
            {f.exit_anchor=candidate.exit_anchor;break;}
        }
    }
    frame.status=status_;frame.features=f;
    if(status_.stage==RingPatchStage::InitialEntry &&
        (ap.reason==RingAPReason::OuterMissing || ap.reason==RingAPReason::OuterCurved))
    {frame.reason=RingFrameReason::UntrustedBorder;return frame;}
    if (status_.stage==RingPatchStage::Leaving)
    {
        frame.follow_boundary=ring_left?RingSide::Right:RingSide::Left;
        if (f.outer_v.x<0 && f.outer_break.x<0)
        {
            // 只续接刚经过近端的角点；远处新支路的V不应再次引导入环。
            // 实测外边界连续时直接使用，不为“有绿线”强造一条补线。
            frame.reason=reaches(outer)?RingFrameReason::Ordinary:RingFrameReason::UntrustedBorder;
            return frame;
        }
    }
    if (status_.stage==RingPatchStage::FirstSeen)
    {
        auto checked=std::move(ap);
        if (checked.reason==RingAPReason::Ready)
        { frame.reason=RingFrameReason::Ready;frame.patch=std::move(checked.patch);return frame; }
        if (checked.reason==RingAPReason::OuterMissing || checked.reason==RingAPReason::OuterCurved)
        { frame.reason=RingFrameReason::UntrustedBorder;return frame; }
    }
    auto patch=make_ring_patch(status_,f,start,binary.size(),top_y);
    if (patch.reason==RingPatchReason::NoPatch) frame.reason=RingFrameReason::Ordinary;
    else if (patch.reason!=RingPatchReason::Ready) frame.reason=RingFrameReason::MissingFeature;
    else
    {
        const bool inferred=status_.stage==RingPatchStage::FirstSeen || status_.stage==RingPatchStage::InitialEntry;
        frame.blocked=inferred?cv::Point(-1,-1):
            blocked_patch_pixel(binary,patch,status_.side);
        // 阶段1/2为有限推断边界，冻结A或中点可在黑区；中线另验白区/遮挡。
        if (!inferred && frame.blocked!=cv::Point(-1,-1)) frame.reason=RingFrameReason::Blocked;
        else { frame.reason=RingFrameReason::Ready;frame.patch=std::move(patch); }
    }
    // 准备入环时，缺V/穿黑只否决补线；本帧真实近端仍可独立构造路径。
    // 不使用I之后的尾段，不把此候选机会当作中线有效；blocked保留补线失败位置。
    if (status_.stage==RingPatchStage::EntryTurn &&
        (frame.reason==RingFrameReason::MissingFeature || frame.reason==RingFrameReason::Blocked) &&
        observed_border_size(left)>=3u*scale && observed_border_size(right)>=3u*scale)
        frame.reason=RingFrameReason::Ordinary;
    return frame;
}
}
