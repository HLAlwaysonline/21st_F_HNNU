// Native-only transport fault test; no camera or motor hardware.
#include "../../communication/vision_debug_server.cpp"
#include <cassert>

int main()
{
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    int capacity = 4096;
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &capacity, sizeof(capacity)) == 0);
    const std::string large(1024 * 1024, 'x');
    std::size_t received = 0;
    std::thread reader([&] {
        char bytes[1024];
        for (ssize_t count; (count = recv(pair[1], bytes, sizeof(bytes), 0)) > 0;)
        {
            received += static_cast<std::size_t>(count);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
    const auto start = std::chrono::steady_clock::now();
    assert(!vision::send_line(pair[0], large));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    assert(elapsed < std::chrono::milliseconds(500));
    shutdown(pair[0], SHUT_WR);
    reader.join();
    assert(received > 0 && received < large.size());
    close(pair[0]);
    close(pair[1]);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    close(pair[1]);
    assert(!vision::send_line(pair[0], "STATE\n")); // No SIGPIPE.
    close(pair[0]);
    std::cout << "PASS: slow partial send has one bounded deadline; closed peer is reported\n";
}
