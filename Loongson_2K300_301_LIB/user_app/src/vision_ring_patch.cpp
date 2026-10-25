#include "vision_ring_patch.hpp"

#include <algorithm>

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
    case RingPatchStage::InitialEntry: // 图1.7：ROI内侧近角→P。
        from = inner_near; to = f.p; patch.boundary = inner;
        break;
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
}
