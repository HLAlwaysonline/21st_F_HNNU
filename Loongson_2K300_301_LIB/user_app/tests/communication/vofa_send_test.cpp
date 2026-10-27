// 在真实套接字上制造背压，不接板端、不访问正在运行的VOFA。
#include "../../communication/vofa.cpp"
#include <cassert>

namespace
{
std::size_t fill(int fd)
{
    int buffer=4096; assert(!setsockopt(fd,SOL_SOCKET,SO_SNDBUF,&buffer,sizeof(buffer)));
    std::array<char,1024> bytes{};
    std::size_t total=0;
    for(;;) {
        const auto n=send(fd,bytes.data(),bytes.size(),MSG_DONTWAIT|MSG_NOSIGNAL);
        if(n<0) { assert(errno==EAGAIN || errno==EWOULDBLOCK); break; }
        assert(n>0); total+=n;
    }
    assert(total>0); return total;
}
}
int main()
{
    int sockets[2]; assert(!socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,sockets));
    const auto queued=fill(sockets[0]);
    timeval timeout{0,200000};
    setsockopt(sockets[1],SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    vofa::Frame frame{}; frame.fill(42);
    std::size_t consumed=0; std::array<unsigned char,36> received{};
    std::thread slow([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        char byte;
        while(consumed<queued && recv(sockets[1],&byte,1,0)==1) ++consumed;
        for(auto& item:received) if(recv(sockets[1],&item,1,0)!=1) break;
    });
    const bool sent=vofa::send_frame(sockets[0],frame);
    slow.join(); close(sockets[0]); close(sockets[1]);
    assert(sent && consumed==queued && received==frame); // 60ms接收停顿不能被20ms期限踢下线。

    assert(!socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,sockets));
    fill(sockets[0]);
    const auto began=std::chrono::steady_clock::now();
    assert(!vofa::send_frame(sockets[0],frame));
    assert(errno==ETIMEDOUT);
    assert(std::chrono::steady_clock::now()-began<std::chrono::seconds(1));
    close(sockets[0]); close(sockets[1]);
    std::cout<<"PASS: 60ms receiver stall survives, permanent backpressure has bounded timeout\n";
}
