#include "main.hpp"
#include "vision.hpp"
#include "teleop.hpp"
#include <cstring>



int main(int argc, char* argv[])
{
    bool ok = false;
    if (argc == 1)
            ok = vision::stream_gray_http();
        else if (argc == 2 && std::strcmp(argv[1], "--teleop") == 0)
            ok = teleop::run_with_vision();
        else
            {
                std::fprintf(stderr, "Usage: %s [--teleop]\n", argv[0]);
                return 2;
            }

    if (!ok)
        {
            lq_log_error("Vision application failed");
            return 1;
        }

    return 0;
}
