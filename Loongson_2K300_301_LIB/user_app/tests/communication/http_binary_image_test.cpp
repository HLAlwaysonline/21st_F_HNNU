// 实际HTTP服务 + 确定的纯二值输入；不打开摄像头、GPIO或电机。
#include "../../../libraries/drv/src/lq_net_image_trans.cpp"
#include <cassert>
#include <iostream>
std::atomic<bool> ls_system_running{true};

int connect_local()
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    timeval timeout{2, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(18982);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    return fd;
}
std::string read_response(int fd)
{
    std::string response;
    char bytes[4096];
    for (;;) {
        const auto count = recv(fd, bytes, sizeof(bytes), 0);
        assert(count >= 0);
        if (!count) break;
        response.append(bytes, count);
    }
    close(fd);
    return response;
}
int main(int argc, char**)
{
    lq_http_image_server server(18982);
    assert(server.is_running());
    cv::Mat storage(122, 162, CV_8UC1, cv::Scalar(0));
    cv::Mat binary = storage(cv::Rect(1,1,160,120)); // 非连续Mat也必须逐行原样传送。
    for (int y=0;y<120;++y) for(int x=0;x<160;++x)
        binary.at<uint8_t>(y,x) = (x+y)%3 ? 255 : 0;
    if (argc == 2) // 提供给Qt的真实C++接口联调，仅模拟像素，不连接硬件。
    {
        std::atomic<bool> publishing{true};
        std::thread producer([&] {
            while (publishing.load()) {
                assert(server.push_binary(binary));
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
        std::cout << "READY" << std::endl;
        std::string stop; std::getline(std::cin, stop);
        publishing=false; producer.join(); server.stop();
        return 0;
    }
    const auto before = binary.clone();
    assert(server.push_binary(binary)); // 无人等待时无复制/编码。
    int fd=connect_local();
    const std::string first="GET /binary.";
    assert(send(fd,first.data(),first.size(),0)==static_cast<ssize_t>(first.size()));
    pollfd event{fd,POLLIN,0};
    assert(poll(&event,1,20)==0);
    const std::string rest="pgm HTTP/1.1\r\nHost: localhost\r\n\r\n";
    assert(send(fd,rest.data(),rest.size(),0)==static_cast<ssize_t>(rest.size()));
    std::atomic<bool> publishing{true};
    std::thread producer([&] {
        while (publishing.load()) {
            assert(server.push_binary(binary));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    const auto response=read_response(fd);
    publishing=false;producer.join();
    assert(response.find("HTTP/1.1 200 OK\r\n")==0);
    assert(response.find("Content-Type: image/x-portable-graymap\r\n")!=std::string::npos);
    assert(response.find("Cache-Control: no-store\r\n")!=std::string::npos);
    const auto body=response.substr(response.find("\r\n\r\n")+4);
    const std::string header="P5\n160 120\n255\n";
    assert(body.substr(0,header.size())==header && body.size()==header.size()+19200);
    for(int y=0;y<120;++y)for(int x=0;x<160;++x)
        assert(static_cast<uint8_t>(body[header.size()+y*160+x])==binary.at<uint8_t>(y,x));
    assert(cv::norm(binary,before,cv::NORM_INF)==0);
    assert(!server.has_clients()); // 纯二值不能触发额外灰度JPEG编码。
    fd=connect_local();
    const std::string request="GET /binary.pgm HTTP/1.1\r\nHost: localhost\r\n\r\n";
    assert(send(fd,request.data(),request.size(),0)==static_cast<ssize_t>(request.size()));
    const auto stale=read_response(fd);
    assert(stale.find("HTTP/1.1 503")==0); // 停帧后不把已缓存的一张旧图冒充实时。
    server.stop();
    std::cout<<"PASS: pure binary HTTP, exact 19200 pixels, ROI strides, no JPEG subscription, stale rejection\n";
}
