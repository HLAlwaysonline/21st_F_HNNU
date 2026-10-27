#include "vision_binary_capture.hpp"
#include <opencv2/imgproc.hpp>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <cassert>
#include <string>
#include <thread>
#include <iostream>
#include <chrono>

int main(int argc, char**)
{
    using namespace vision;
    auto config=camera_debug_config();
    config.auto_threshold = false;
    config.threshold = 70;
    cv::Mat gray(120, 160, CV_8UC1);
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.at<unsigned char>(y,x) = (x + 2*y) % 256;
    const auto roi=processing_roi(gray.size(),config);
    assert(roi==cv::Rect(0,25,160,68)); // 保留起扫92行；两端均含，未改变原图坐标。
    cv::Mat binary, expected(gray.size(),CV_8UC1,cv::Scalar(kRoadBlack));
    auto expected_crop=expected(roi);
    assert(threshold_frame(gray, config, binary) == 70);
    cv::threshold(gray(roi), expected_crop, 70, 255, cv::THRESH_BINARY);
    assert(cv::countNonZero(binary != expected) == 0);
    config.auto_threshold = true;
    const auto used = threshold_frame(gray, config, binary);
    assert(used == cv::threshold(gray(roi), expected_crop, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU));
    assert(cv::countNonZero(binary != expected) == 0);
    auto changed=gray.clone();
    changed.rowRange(0,25).setTo(0); changed.rowRange(93,120).setTo(255);
    cv::Mat other;
    assert(threshold_frame(changed,config,other)==used && cv::countNonZero(other!=binary)==0);
    assert(binary.at<unsigned char>(24,80)==kRoadBlack && binary.at<unsigned char>(93,80)==kRoadBlack);
    for(int skip:{0,27,40,63})
    {
        auto c=config; c.bottom_skip=skip; c.lookahead=119-skip-55;
        const auto r=processing_roi(gray.size(),c);
        assert(r.y==25 && r.br().y==120-skip && r.height==95-skip);
    }
    auto bad=config; bad.bottom_skip=120;
    assert(processing_roi(gray.size(),bad).empty());
    assert(processing_roi(cv::Size(160,68),config).empty()); // 不能把裁切高度当缩放后的标定尺寸。

    // --emit用于把真实C++协议交给电脑端接收器验证；不需要相机/电机/文件。
    if (argc > 1)
    {
        const std::string header = "BINARY_CAPTURE 1 160 120 19200 2 90 90000\n"
            "CONFIG 70 1 27 6 18 37 15 13 4\n";
        assert(write_capture_bytes(1, header.data(), header.size()));
        for (unsigned i = 1; i <= 2; ++i)
            assert(write_capture_frame(1, binary, i, i*11111111ULL, int(used)));
        assert(write_capture_bytes(1, "END 2\n", 6));
        return 0;
    }
    const auto before = binary.clone();
    for (bool strided : {false, true})
    {
        cv::Mat padded(120, 170, CV_8UC1, cv::Scalar(125));
        auto view = padded.colRange(5, 165);
        binary.copyTo(view);
        const auto& source = strided ? view : binary;
        int fds[2];
        assert(pipe(fds) == 0);
        assert(fcntl(fds[1], F_SETFL, O_NONBLOCK) == 0);
        std::string received;
        std::thread reader([&] {
            char bytes[137];
            ssize_t count;
            while ((count = read(fds[0], bytes, sizeof(bytes))) > 0) received.append(bytes, count);
        });
        assert(write_capture_frame(fds[1], source, 7, 123456789, int(used)));
        close(fds[1]);
        reader.join();
        close(fds[0]);
        const auto header = "FRAME 7 123456789 " + std::to_string(int(used)) + "\n";
        assert(received.substr(0, header.size()) == header);
        assert(received.substr(header.size()) == std::string(
            reinterpret_cast<const char*>(binary.data), binary.total()));
    }
    assert(cv::countNonZero(binary != before) == 0);
    assert(!write_capture_frame(-1, binary, 0, 123, 70));
    assert(!write_capture_frame(-1, binary, 1, 0, 70));
    assert(!write_capture_frame(-1, binary, 1, 123, 256));
    assert(!write_capture_frame(-1, cv::Mat(120,160,CV_8UC3), 1, 123, 70));
    assert(!write_capture_frame(-1, cv::Mat(240,320,CV_8UC1), 1, 123, 70));
    assert(!write_capture_frame(-1, binary, 1, 123, 70));
    signal(SIGPIPE, SIG_IGN);
    int fds[2];
    assert(pipe(fds) == 0);
    close(fds[0]);
    assert(!write_capture_frame(fds[1], binary, 1, 123, 70));
    close(fds[1]);
    assert(pipe(fds) == 0);
    assert(fcntl(fds[1], F_SETFL, O_NONBLOCK) == 0);
    char fill[4096]{};
    while (write(fds[1], fill, sizeof(fill)) > 0) {}
    const auto started = std::chrono::steady_clock::now();
    assert(!write_capture_frame(fds[1], binary, 1, 123, 70));
    const auto elapsed = std::chrono::steady_clock::now() - started;
    assert(elapsed >= std::chrono::milliseconds(1800) && elapsed < std::chrono::seconds(4));
    close(fds[0]);
    close(fds[1]);
    std::cout << "binary threshold/short-write/strided/disconnect checks passed\n";
}
