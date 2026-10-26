#include "vision_ring_patch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <opencv2/imgproc.hpp>

namespace vision
{
bool RingPatchMachine::start(RingSide side)
{
    if (status_.stage != RingPatchStage::Normal ||
        (side != RingSide::Left && side != RingSide::Right)) return false;
    status_.stage = RingPatchStage::FirstSeen;
    status_.side = side;
    return true;
}

bool RingPatchMachine::advance(RingPatchStage next)
{
    if (status_.stage == RingPatchStage::Normal) return false;
    const auto expected = status_.stage == RingPatchStage::Leaving ? RingPatchStage::Normal :
        static_cast<RingPatchStage>(static_cast<unsigned>(status_.stage) + 1);
    if (next != expected) return false;
    status_.stage = next;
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
    const cv::Point outer_near(left ? size.width - 1 : 0, start.y);
    const cv::Point inner_far(inner_near.x, top_y);
    cv::Point from, to;
    switch (status.stage)
    {
    case RingPatchStage::FirstSeen: // 图1.6：A→P，补内侧。
        from = f.a; to = f.p; patch.boundary = inner;
        break;
    case RingPatchStage::InitialEntry: // 用户确认：外侧实测起点→内侧V，补外侧以引导入环。
    case RingPatchStage::FirstExit: // 图1.8/1.9：外侧实测近端→内侧V，补外侧。
        from = {left ? start.right_x : start.left_x, start.y};
        to = f.inner_v; patch.boundary = outer;
        break;
    case RingPatchStage::EntryTurn: // 图1.10：ROI外侧近角→外侧V。
        from = outer_near; to = f.outer_v; patch.boundary = outer;
        break;
    case RingPatchStage::Inside: // 图1.11～1.13：无断裂不补；有断裂时补外侧至内侧远角。
        if (f.outer_break == cv::Point(-1, -1)) { patch.reason = RingPatchReason::NoPatch; return patch; }
        from = f.outer_break; to = inner_far; patch.boundary = outer;
        break;
    case RingPatchStage::Leaving: // 图1.14：ROI内侧近角→内侧断裂点。
        from = inner_near; to = f.inner_break; patch.boundary = inner;
        break;
    case RingPatchStage::Normal:
    case RingPatchStage::ExitApproach: // 状态6依靠正常巡线，不强制补线。
        patch.reason = RingPatchReason::NoPatch;
        return patch;
    }
    const auto inside = [&](cv::Point p) {
        return p.x >= 0 && p.x < size.width && p.y >= top_y && p.y <= start.y;
    };
    if (!inside(from) || !inside(to))
    {
        patch.reason = RingPatchReason::MissingFeature;
        patch.boundary = RingSide::None;
        return patch;
    }
    if (from.y == to.y) { patch.boundary = RingSide::None; return patch; }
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
    bool points_only=false)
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
    const auto white = [&](int x, int y) { return road_pixel_at(binary,cx(x),y) == kRoadWhite; };
    const auto& inner = mirrored ? right : left;
    const auto& outer = mirrored ? left : right;
    if (left.points.empty() || right.points.empty() || left.points.size() > 2401 || right.points.size() > 2401 ||
        left.stop_reason==BorderStopReason::InvalidSeed || right.stop_reason==BorderStopReason::InvalidSeed ||
        left.points.front() != cv::Point(start.left_x,start.y) ||
        right.points.front() != cv::Point(start.right_x,start.y)) return result;
    // 复用首次无效采样之前的轮廓，逐行索引只建一次，不用画框辅助段伪造A点。
    std::array<int,240> ir, ix, outside, px, black_width;
    ir.fill(-1); ix.fill(-1); outside.fill(-1); px.fill(-1); black_width.fill(0);
    for (const auto* border : {&inner,&outer})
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
    const int scale=binary.cols/160, support=4*scale, search=12*scale;
    const bool first=status.stage==RingPatchStage::FirstSeen;
    const bool entry=status.stage==RingPatchStage::InitialEntry;
    cv::Point from(side==RingSide::Left?start.right_x:start.left_x,start.y);
    if (first)
    {
        int a_index=-1;
        result.reason=RingAPReason::NoA;
        for (int y=start.y-1; y>=top_y && a_index<0; --y)
        {
            if (ir[y+1]<0 || (ir[y]>=0 && ir[y+1]-ir[y]<6*scale)) continue;
            const int seed=ix[y+1], count=static_cast<int>(observed_border_size(inner));
            for (int i=std::max(support,seed-search); i<=std::min(count-support-1,seed+search); ++i)
            {
                const auto p=inner.points[i], before=inner.points[i-support], after=inner.points[i+support];
                if (before.y-p.y>=2*scale && cx(p.x)>=cx(before.x) && cx(p.x)-cx(after.x)>=3*scale &&
                    after.y>=p.y-2*scale && p.y<=start.y-8*scale &&
                    (a_index<0 || cx(p.x)>cx(inner.points[a_index].x))) a_index=i;
            }
        }
        if (a_index<0 && !points_only) return result;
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
        else if (!points_only) return result; // 先绕回头弯的轮廓不是初见入口。
    }
    // P取主赛道白段左端的凸点，不取绕大白弯的外轮廓，也不从黑岛中心取点。
    // 只在ROI内扫描外侧实测边界以内的行；不复制/旋转图像，不改黑白像素。
    for (int y=top_y; y<=start.y; ++y)
    {
        int r=outside[y];
        if (r<=0 || r>=binary.cols-1 || !white(r,y)) { outside[y]=-1; continue; }
        const int limit=std::min(binary.cols-2,r+2*scale);
        while (r<limit && white(r+1,y)) ++r;
        if (road_pixel_at(binary,cx(r+1),y)!=kRoadBlack) { outside[y]=-1; continue; }
        outside[y]=r;
        if (y>from.y-5*scale) continue;
        int x=r;
        while (x>=0 && white(x,y)) --x;
        if (x<5*scale || r-x<6*scale || road_pixel_at(binary,cx(x),y)!=kRoadBlack) continue;
        int end=x;
        while (end>=0 && road_pixel_at(binary,cx(end),y)==kRoadBlack) --end;
        px[y]=x+1; black_width[y]=x-end;
    }
    // 用逐行黑段的8连通关系确认黑岛闭合，不将外部黑支路的凸点冒充P。
    // ponytail: 只接受每行一段、无分叉的岛；分裂/触及ROI/未知像素即拒绝，不做整图标记。
    const auto enclosed = [&](int x,int y) {
        for (int direction:{-1,1})
        {
            int lo=x, hi=x;
            for (int row=y; ;row+=direction)
            {
                if (row<=top_y || row>=start.y) return false;
                int seed=lo;
                while (seed<=hi && road_pixel_at(binary,cx(seed),row)==kRoadWhite) ++seed;
                if (seed>hi) break;
                if (road_pixel_at(binary,cx(seed),row)!=kRoadBlack) return false;
                int a=seed,b=seed;
                while (a>0 && road_pixel_at(binary,cx(a-1),row)==kRoadBlack) --a;
                while (b<binary.cols-1 && road_pixel_at(binary,cx(b+1),row)==kRoadBlack) ++b;
                if (a==0 || b==binary.cols-1 || !white(a-1,row) || !white(b+1,row)) return false;
                for (int k=b+1;k<=hi;++k) if (!white(k,row)) return false;
                lo=a-1;hi=b+1;
            }
        }
        return true;
    };
    int py=-1;
    // 状态2只找V，不再运行P候选/黑岛闭合检查。
    const int gap=3*scale;
    for (int y=from.y-8*scale; !entry && y>=top_y+gap; --y)
        if (px[y]>=0 && px[y-gap]>=0 && px[y+gap]>=0 && black_width[y]>=6*scale &&
            px[y]-std::max(px[y-gap],px[y+gap])>=2*scale && (py<0 || px[y]>px[py]) &&
            enclosed(px[y]-1,y)) py=y;
    result.reason=RingAPReason::NoP;
    if (py>=0) result.features.p={cx(px[py]),py};
    if (points_only || entry)
    {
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
                if (road_pixel_at(binary,cx(x),row)!=kRoadBlack) break;
                while (x>0 && road_pixel_at(binary,cx(x-1),row)==kRoadBlack) --x;
                if (x==0) { attached=true;break; }
            }
            if (attached) { result.features.inner_v={cx(px[y]),y};break; }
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
        if (std::abs(outside[y]-(slope*y+intercept))>4*scale)
        { result.reason=RingAPReason::OuterCurved; return result; }
    auto patch=make_ring_patch(status,result.features,start,binary.size(),top_y);
    result.reason=RingAPReason::PatchBlocked;
    cv::Point previous=from;
    for (const auto p:patch.points)
    {
        // 在统一左环坐标取整后再镜像，避免x恰为半像素时两侧选到不同白/黑像素。
        const int x=static_cast<int>(std::lround(mirrored?binary.cols-1-p.x:p.x));
        const cv::Point pixel(cx(x),static_cast<int>(p.y));
        cv::LineIterator line(binary,previous,pixel,8);
        for (int i=0; i<line.count; ++i,++line)
            if (**line!=kRoadWhite || vehicle_occluded(line.pos().x,line.pos().y,binary.size())) return result;
        previous=pixel;
    }
    if (patch.reason!=RingPatchReason::Ready || patch.points.empty()) return result;
    result.patch=std::move(patch);
    result.reason=RingAPReason::Ready;
    return result;
}

RingAPResult locate_ring_ap(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, RingSide side, int top_y)
{
    return locate_ring_points(binary,start,left,right,{RingPatchStage::FirstSeen,side},top_y);
}

RingPatchFeatures locate_ring_landmarks(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, RingSide side, int top_y)
{
    return locate_ring_points(binary,start,left,right,{RingPatchStage::FirstSeen,side},top_y,true).features;
}

RingAPResult locate_ring_entry(const cv::Mat& binary, const StartLine& start,
    const BorderTrace& left, const BorderTrace& right, const RingPatchStatus& status, int top_y)
{
    if (status.stage!=RingPatchStage::InitialEntry) return {};
    return locate_ring_points(binary,start,left,right,status,top_y);
}
}
