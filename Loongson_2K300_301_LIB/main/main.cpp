#include "main.hpp"
#include "vision.hpp"
#include "teleop.hpp"
#include "cruise.hpp"
#include "vision_binary_capture.hpp"
#include <cstring>
#include <cerrno>
#include <climits>
#include <cstdlib>



int main(int argc, char* argv[])
{
    bool ok = false;
    if (argc == 3 && std::strcmp(argv[1], "--binary-export") == 0)
        {
            char* end = nullptr;
            errno = 0;
            const auto count = std::strtoul(argv[2], &end, 10);
            if (errno || argv[2][0] < '0' || argv[2][0] > '9' || *end || !count || count > UINT_MAX)
            {
                std::fprintf(stderr, "--binary-export需要正整数帧数。\n");
                return 2;
            }
            ok = vision::export_binary(static_cast<unsigned>(count));
        }
    else if (argc == 1)
            ok = teleop::run_with_vision(false);
        else if (argc == 2 && std::strcmp(argv[1], "--teleop") == 0)
            ok = teleop::run_with_vision();
        else if (argc == 2 && std::strcmp(argv[1], "--cruise-check") == 0)
            ok = cruise::run_with_vision();
        else if (argc == 3 &&
                 (std::strcmp(argv[1], "--cruise-check") == 0 || std::strcmp(argv[1], "--cruise") == 0) &&
                 (std::strcmp(argv[2], "1") == 0 || std::strcmp(argv[2], "-1") == 0))
            ok = cruise::run_with_vision(std::strcmp(argv[1], "--cruise") == 0,
                                       std::strcmp(argv[2], "1") == 0 ? 1 : -1);
        else
            {
                std::fprintf(stderr,
                    "用法：%s [--teleop | --cruise-check [1|-1] | --cruise 1|-1 | --binary-export 帧数]\n"
                    "无参数运行视觉与负压控制，两轮电机不初始化；负压默认关闭，开启默认6%%。\n"
                    "--cruise-check两轮电机PWM为0；--cruise允许上位机启动动力；均支持负压开关。\n"
                    "方向系数：Z乘系数后右转为正，未实测前不能启用动力。\n", argv[0]);
                return 2;
            }

    if (!ok)
        {
            lq_log_error("应用运行失败");
            return 1;
        }

    return 0;
}
