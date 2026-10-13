// Portable socket-path test: no camera, JPEG encoding, GPIO or PWM is exercised.
#include "lq_net_image_trans.hpp"
#include "lq_signal_handle.hpp"

#include <cassert>
#include <chrono>
#include <ctime>
#include <iostream>
#include <thread>

std::atomic<bool> ls_system_running{true};

double cpu_ms()
{
    timespec value{};
    assert(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &value) == 0);
    return value.tv_sec * 1000.0 + value.tv_nsec / 1000000.0;
}

int main()
{
    lq_http_image_server server(18980);
    assert(server.is_running());
    const double before = cpu_ms();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double idle_cpu = cpu_ms() - before;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(18980);
    assert(inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
    timeval timeout{1, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    const auto start = std::chrono::steady_clock::now();
    assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    const char request[] = "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
    assert(send(fd, request, sizeof(request) - 1, MSG_NOSIGNAL) == sizeof(request) - 1);
    char buffer[4096];
    const auto received = recv(fd, buffer, sizeof(buffer), 0);
    assert(received > 0);
    assert(std::string(buffer, static_cast<std::size_t>(received)).find("HTTP/1.1 200 OK") == 0);
    assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
    while (recv(fd, buffer, sizeof(buffer), 0) > 0) {}
    close(fd);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto stop_start = std::chrono::steady_clock::now();
    server.stop();
    assert(std::chrono::steady_clock::now() - stop_start < std::chrono::milliseconds(500));
    assert(!server.is_running());
    assert(server.start(18980));
    server.stop();
    std::cout << "PASS: idle wait, HTTP connection, bounded stop, restart; idle CPU time="
              << idle_cpu << " ms / 300 ms wall time\n";
}
