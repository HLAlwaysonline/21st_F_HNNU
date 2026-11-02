#include "vision_preview.hpp"
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    cv::Mat gray(120, 160, CV_8UC1);
    for (int y = 0; y < gray.rows; ++y) gray.row(y).setTo(y);
    const auto before = gray.clone();
    const cv::Mat h = cv::Mat::eye(3, 3, CV_64FC1);
    for (const int rows : {68, 120})
    {
        cv::Mat overlay(rows, 160, CV_8UC3, cv::Scalar(4, 5, 6));
        const auto unchanged = overlay.clone();
        const cv::Rect roi(0, 25, 160, 68);
        vision::draw_birdseye_inset(overlay, gray, h, roi);
        const int width = cvRound(160 / std::sqrt(8.0));
        const int height = cvRound(rows / std::sqrt(8.0));
        assert(std::abs(double(width * height) / (160 * rows) - 0.125) < 0.004);
        assert(std::abs(double(width) / height / (160.0 / rows) - 1) < 0.025);
        assert(cv::norm(overlay(cv::Rect(0, 0, 160 - width, rows)),
                        unchanged(cv::Rect(0, 0, 160 - width, rows)), cv::NORM_INF) == 0);
        assert(cv::norm(overlay.rowRange(height, rows), unchanged.rowRange(height, rows), cv::NORM_INF) == 0);
        const auto pixel = overlay.at<cv::Vec3b>(height / 2, 160 - width + width / 2);
        const double expected_y = 25 + 67 * 0.25 + (height / 2) * (67 * 0.75) / (height - 1);
        assert(std::abs(pixel[0] - expected_y) <= 1 && pixel[0] == pixel[1] && pixel[1] == pixel[2]);
        const auto first = overlay.clone();
        cv::Mat next(gray.size(), gray.type(), cv::Scalar(170));
        vision::draw_birdseye_inset(overlay, next, h, roi);
        assert(overlay.at<cv::Vec3b>(height / 2, 160 - width + width / 2)[0] == 170);
        assert(cv::norm(first, overlay, cv::NORM_INF) > 0);
        assert(cv::norm(gray, before, cv::NORM_INF) == 0);
        const auto valid = overlay.clone();
        for (const cv::Mat& invalid : std::vector<cv::Mat>{cv::Mat(), cv::Mat::zeros(3, 3, CV_64FC1)})
        {
            vision::draw_birdseye_inset(overlay, gray, invalid, roi);
            assert(cv::norm(overlay, valid, cv::NORM_INF) == 0);
        }
        vision::draw_birdseye_inset(overlay, gray, h, cv::Rect(0, -1, 160, 68));
        assert(cv::norm(overlay, valid, cv::NORM_INF) == 0);
    }
    std::cout << "PASS: inset area/aspect/position, original coordinates, same-frame refresh and invalid mapping\n";
}
