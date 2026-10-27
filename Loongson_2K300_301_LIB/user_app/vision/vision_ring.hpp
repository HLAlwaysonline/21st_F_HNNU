#ifndef USER_APP_VISION_RING_HPP
#define USER_APP_VISION_RING_HPP

#include "vision.hpp"

namespace vision
{
// 十字模块仍使用这套阶段编号判断是否避让圆环；新圆环补线另用RingPatchStage。
enum class RingPhase : std::uint8_t
{
    Normal = 0, Approach = 1, EntryGap = 11, Entering = 21,
    Inside = 31, Exiting = 41, Recovering = 61, Fault = 255
};
enum class RingSide : std::uint8_t { None, Left, Right };
}
#endif
