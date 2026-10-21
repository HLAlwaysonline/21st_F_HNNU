#include "main.hpp"
#include "vision.hpp"
#include "teleop.hpp"
#include "cruise.hpp"
#include <cstring>



int main(int argc, char* argv[])
{
    bool ok = false;
    if (argc == 1)
            ok = vision::stream_gray_http();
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
                    "用法：%s [--teleop | --cruise-check [1|-1] | --cruise 1|-1]\n"
                    "无参数只运行视觉；--cruise-check实际PWM为0；--cruise允许上位机启动动力。\n"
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
