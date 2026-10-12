#include "vision_debug_server.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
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

int main()
{
    std::atomic<bool> running{true};
    vision::DebugServer server(running);
    assert(server.start());
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    timeval timeout{1, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(8091);
    assert(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
    assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    assert(read_line(fd) == "BOARDVISION 1");
    send_text(fd, "GET\n");
    assert(read_line(fd).find("STATE 1 0 ") == 0);
    assert(read_line(fd).find("PATH 1 0 ") == 0);
    assert(read_line(fd).find("SYSTEM 1 ") == 0);
    vision::ElementDiagnostic diagnostic;
    diagnostic.frame = 41;
    vision::VisionResult path;
    path.frame = 41;
    const auto previous = server.config();
    server.publish(diagnostic, path, previous);
    send_text(fd, "SET 130 0 55 15 40 60 32 28 9\n");
    const std::string updated = read_line(fd);
    assert(updated.find("STATE 1 41 ") == 0);
    std::ostringstream previous_fields;
    previous_fields << ' ' << previous.threshold << ' ' << int(previous.auto_threshold) << ' '
                    << previous.bottom_skip << ' ' << previous.min_width << ' '
                    << previous.max_shift << ' ' << previous.lookahead << ' '
                    << previous.cross_expand << ' ' << previous.ring_expand << ' '
                    << previous.stable_limit;
    assert(updated.find(previous_fields.str()) != std::string::npos);
    assert(read_line(fd).find("PATH 1 41 ") == 0);
    assert(read_line(fd).find("SYSTEM 1 ") == 0);
    const vision::DebugConfig config = server.config();
    assert(config.threshold == 130 && !config.auto_threshold);
    assert(config.bottom_skip == 55 && config.lookahead == 60);
    send_text(fd, "SET 130 0 239 15 40 60 32 28 9\n");
    assert(read_line(fd) == "ERR range");
    assert(server.config().bottom_skip == 55);
    diagnostic.frame = 42;
    diagnostic.candidate = 1;
    diagnostic.left_expand = 34;
    diagnostic.right_expand = 35;
    path.frame = 42;
    path.timestamp_ms = 123456;
    path.valid = true;
    path.target_y = 129;
    path.center_x2 = 321;
    path.deviation_x2 = 1;
    path.road_width = 181;
    path.valid_rows = 61;
    server.publish(diagnostic, path, config);
    send_text(fd, "GET\n");
    const std::string applied = read_line(fd);
    assert(applied.find("STATE 1 42 ") == 0);
    assert(applied.find(" 130 0 55 15 40 60 32 28 9") != std::string::npos);
    assert(read_line(fd) == "PATH 1 42 123456 1 129 321 1 181 61");
    assert(read_line(fd).find("SYSTEM 1 ") == 0);
    close(fd);
    running.store(false);
    std::cout << "PASS: board debug protocol, system telemetry and parameter validation\n";
}
