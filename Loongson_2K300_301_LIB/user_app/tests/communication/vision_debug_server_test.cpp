#include "vision_debug_server.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <fstream>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

namespace
{
std::string read_line(int fd)
{
    std::string line;
    char byte = 0;
    while (recv(fd, &byte, 1, 0) == 1 && byte != '\n') line += byte;
    return line;
}
void send_text(int fd, const char* text)
{
    assert(send(fd, text, std::strlen(text), 0) ==
           static_cast<ssize_t>(std::strlen(text)));
}
}

int main(int argc, char** argv)
{
    assert(argc == 2); // 测试路径由调用者放在已授权的Data目录。
    unlink(argv[1]);
    std::atomic<bool> running{true};
    std::atomic<bool> moving{false};
    vision::DebugServer server(running, argv[1], [&] {
        cruise::MotorState state;
        state.mode = moving.load() ? cruise::MotorMode::Cruise : cruise::MotorMode::Stopped;
        state.powered = true;
        state.age_ms = 5;
        state.left_target_mps = 0.3; state.right_target_mps = 0.25;
        state.left_mps = 0.29; state.right_mps = 0.24;
        state.left_pwm = 600; state.right_pwm = 500;
        return state;
    });
    server.publish_camera(0, 90, 90, true);
    assert(server.config().lookahead == 31); // 动态策略的近端基准61行。
    assert(server.start());
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    timeval timeout{1, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    sockaddr_in address{};
    address.sin_family = AF_INET; address.sin_port = htons(8091);
    assert(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
    assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    assert(read_line(fd) == "BOARDVISION 5");
    send_text(fd, "SAVE5 130 0 27 6 18 31 15 13 4\n");
    assert(read_line(fd) == "SAVED 5 130 0 27 6 18 31 15 13 4");
    assert(read_line(fd).find("STATE 5 0 ") == 0);
    assert(read_line(fd).find("PATH 5 0 ") == 0);
    assert(read_line(fd).find("SYSTEM 1 ") == 0);
    assert(read_line(fd) == "CAMERA 1 0 90 90000 2");
    assert(read_line(fd) == "MOTION 1 5 1 0 300 250 290 240 600 500");
    assert(read_line(fd).find("MAIN_BYPASS 1 ")==0);
    assert(server.config().lookahead == 31);
    vision::DebugServer restarted(running, argv[1]);
    assert(restarted.config().lookahead == 31 && restarted.config().bottom_skip == 27);
    assert(!restarted.config().auto_threshold);
    send_text(fd, "SAVE5 130 0 100 6 18 31 15 13 4\n");
    assert(read_line(fd) == "ERR range");
    vision::DebugServer unchanged(running, argv[1]);
    assert(unchanged.config().lookahead == 31);
    const std::string temp = std::string(argv[1]) + ".tmp";
    assert(mkdir(temp.c_str(), 0700) == 0); // 制造可重复的写盘失败，不覆盖旧保存值。
    send_text(fd, "SAVE5 131 0 27 6 18 31 15 13 4\n");
    assert(read_line(fd) == "ERR persist");
    assert(server.config().lookahead == 31);
    assert(rmdir(temp.c_str()) == 0);
    vision::DebugServer after_failure(running, argv[1]);
    assert(after_failure.config().lookahead == 31);
    send_text(fd, "CAMERA_FPS 0\n");
    assert(read_line(fd) == "ERR camera_range");
    send_text(fd, "CAMERA_FPS 181\n");
    assert(read_line(fd) == "ERR camera_range");
    moving.store(true);
    send_text(fd, "CAMERA_FPS 60\n");
    assert(read_line(fd) == "ERR camera_moving");
    moving.store(false);
    send_text(fd, "CAMERA_FPS 60\n");
    for (int i = 0; i < 3; ++i) assert(!read_line(fd).empty());
    assert(read_line(fd) == "CAMERA 1 1 60 90000 1"); // 排队尚未改变摄像头。
    assert(read_line(fd).find("MOTION 1 ") == 0);
    assert(read_line(fd).find("MAIN_BYPASS 1 ")==0);
    assert(server.camera_status().requested == 60);
    server.publish_camera(1, 60, 30000.0 / 1001, true);
    server.publish_camera(0, 90, 90, true); // 迟到的旧确认不能覆盖新请求。
    send_text(fd, "GET\n");
    for (int i = 0; i < 3; ++i) assert(!read_line(fd).empty());
    assert(read_line(fd) == "CAMERA 1 1 60 29970 2");
    assert(read_line(fd).find("MOTION 1 ") == 0);
    assert(read_line(fd).find("MAIN_BYPASS 1 ")==0);
    send_text(fd, "DRIVE 9000 9000\n");
    assert(read_line(fd) == "ERR syntax"); // 诊断连接没有底盘控制入口。
    // 默认位置按真实可执行文件定位，与工作目录无关。测试二进制也位于Data。
    char executable[4096];
    const auto count = readlink("/proc/self/exe", executable, sizeof(executable));
    assert(count > 0 && count < static_cast<ssize_t>(sizeof(executable)));
    const std::string executable_path(executable, count);
    const auto default_path = executable_path.substr(0, executable_path.find_last_of('/')) + "/vision_params.conf";
    {
        std::ifstream source(argv[1]);
        std::ofstream target(default_path); target << source.rdbuf();
    }
    assert(chdir("/") == 0);
    vision::DebugServer default_location(running);
    assert(default_location.config().lookahead == 31);
    unlink(default_path.c_str());
    // V3固定目标只迁移其余参数，V4迁移为新自动基准。
    { std::ofstream old(argv[1]); old << "VISION_PARAMS 3 141 0 30 7 16 25 15 13 4\n"; }
    vision::DebugServer migrated(running, argv[1]);
    assert(migrated.config().threshold == 141 && migrated.config().bottom_skip == 30);
    assert(migrated.config().lookahead == 28); // start89-61，不恢复旧y64。
    send_text(fd, "SET 130 0 27 6 18 31 15 13 4\n");
    assert(read_line(fd) == "ERR syntax"); // 旧上位机不能再写固定前瞻。
    send_text(fd, "SAVE5 130 0 27 6 18 34 15 13 4\n");
    assert(read_line(fd) == "ERR range");
    { std::ofstream old(argv[1]); old << "VISION_PARAMS 4 142 1 27 6 18 37 15 13 4\n"; }
    vision::DebugServer migrated4(running, argv[1]);
    assert(migrated4.config().threshold==142 && migrated4.config().lookahead==31);
    send_text(fd, "SET4 130 0 27 6 18 37 15 13 4\n");
    assert(read_line(fd)=="ERR syntax");
    close(fd); running.store(false);
    std::cout << "PASS: V5 cropped adaptive 20..36 save/reload, V3/V4 migration, invalid-save preservation\n";
}
