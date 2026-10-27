// Portable socket-path test: no camera, JPEG encoding, GPIO or PWM is exercised.
// Include the implementation to exercise its internal complete-send helper.
// Native build from repo root (architecture macro only bypasses the vendor header guard):
// g++ -std=c++11 -pthread -D__loongarch__ -ffunction-sections -fdata-sections -Wl,--gc-sections \
//   -ILoongson_2K300_301_LIB/libraries/drv/inc -ILoongson_2K300_301_LIB/libraries/common/inc \
//   -ILoongson_2K300_301_LIB/tools/LQ_Dep_libs/opencv_install/include/opencv4 \
//   Loongson_2K300_301_LIB/user_app/tests/communication/http_image_server_wait_test.cpp \
//   Loongson_2K300_301_LIB/libraries/common/src/lq_base_class.cpp -o /tmp/http_image_server_wait_test
#include "../../../libraries/drv/src/lq_net_image_trans.cpp"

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

void complete_send_test()
{
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    int buffer_size = 4096;
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &buffer_size, sizeof(buffer_size)) == 0);
    timeval timeout{0, 200000};
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0);
    std::vector<char> sent(1024 * 1024);
    for (std::size_t i = 0; i < sent.size(); ++i) sent[i] = static_cast<char>(i % 251);
    std::vector<char> received;
    std::thread reader([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        char bytes[4096];
        while (received.size() < sent.size())
        {
            const auto count = recv(pair[1], bytes, sizeof(bytes), 0);
            if (count <= 0) break;
            received.insert(received.end(), bytes, bytes + count);
            std::this_thread::sleep_for(std::chrono::milliseconds(6));
        }
    });
    const auto progress_start = std::chrono::steady_clock::now();
    const bool complete = send_all(pair[0], sent.data(), sent.size(), ls_system_running);
    shutdown(pair[0], SHUT_WR);
    reader.join();
    assert(complete && received == sent);
    assert(std::chrono::steady_clock::now() - progress_start > std::chrono::seconds(1));
    close(pair[0]);
    close(pair[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &buffer_size, sizeof(buffer_size)) == 0);
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0);
    const auto start = std::chrono::steady_clock::now();
    assert(!send_all(pair[0], sent.data(), sent.size(), ls_system_running));
    assert(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1500));
    close(pair[0]);
    close(pair[1]);

    // 对端不读时，服务停止仍可通过shutdown打断阻塞发送。
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &buffer_size, sizeof(buffer_size)) == 0);
    timeout = timeval{3, 0};
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0);
    bool cancelled = false;
    std::thread sender([&] {
        cancelled = !send_all(pair[0], sent.data(), sent.size(), ls_system_running);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto shutdown_start = std::chrono::steady_clock::now();
    shutdown(pair[0], SHUT_RDWR);
    sender.join();
    assert(cancelled);
    assert(std::chrono::steady_clock::now() - shutdown_start < std::chrono::milliseconds(500));
    close(pair[0]);
    close(pair[1]);
}

int connect_local()
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(18980);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    return fd;
}

int main()
{
    complete_send_test();
    lq_http_image_server server(18980);
    assert(server.is_running());
    assert(!server.has_clients());
    // TCP may split the request target or headers at any byte.
    const int fragmented = connect_local();
    const char first[] = "GET /str";
    assert(send(fragmented, first, sizeof(first) - 1, 0) == sizeof(first) - 1);
    pollfd pending{fragmented, POLLIN, 0};
    assert(poll(&pending, 1, 50) == 0); // Never answer an incomplete request.
    const char rest[] = "eam HTTP/1.1\r\nHost: localhost\r\n\r\n";
    assert(send(fragmented, rest, sizeof(rest) - 1, 0) == sizeof(rest) - 1);
    char header[1024];
    const auto header_size = recv(fragmented, header, sizeof(header), 0);
    assert(header_size > 0);
    assert(std::string(header, header_size).find("multipart/x-mixed-replace") != std::string::npos);
    shutdown(fragmented, SHUT_RDWR);
    close(fragmented);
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
    const int stream = connect_local();
    const char stream_request[] = "GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n";
    assert(send(stream, stream_request, sizeof(stream_request) - 1, MSG_NOSIGNAL) == sizeof(stream_request) - 1);
    assert(recv(stream, buffer, sizeof(buffer), 0) > 0);
    assert(server.has_clients());
    const double stream_before = cpu_ms();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double stream_idle_cpu = cpu_ms() - stream_before;
    const int no_request = connect_local();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto stop_start = std::chrono::steady_clock::now();
    server.stop();
    assert(std::chrono::steady_clock::now() - stop_start < std::chrono::milliseconds(500));
    assert(!server.is_running());
    assert(!server.has_clients());
    close(stream);
    close(no_request);
    assert(server.start(18980));
    server.stop();
    std::cout << "PASS: complete/blocked send, idle stream wait, HTTP connection, bounded active-client stop, restart; idle CPU time="
              << idle_cpu << " ms, stream idle CPU time=" << stream_idle_cpu
              << " ms / 300 ms wall time\n";
}
