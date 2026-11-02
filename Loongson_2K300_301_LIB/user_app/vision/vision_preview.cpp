#include "vision_preview.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace vision
{
void draw_birdseye_inset(cv::Mat& overlay, const cv::Mat& gray,
                        const cv::Mat& h, const cv::Rect& roi)
{
    if (overlay.type() != CV_8UC3 || overlay.cols < 12 || overlay.rows < 12 ||
        gray.empty() || gray.type() != CV_8UC1 || h.size() != cv::Size(3, 3) ||
        h.type() != CV_64FC1 || !cv::checkRange(h) || roi.width < 2 || roi.height < 4 ||
        (roi & cv::Rect(0, 0, gray.cols, gray.rows)) != roi)
        return;

    const cv::Size size(std::max(2, cvRound(overlay.cols / std::sqrt(8.0))),
                        std::max(2, cvRound(overlay.rows / std::sqrt(8.0))));
    // 远端避开裁切区最上方的地平线附近；近端取有效区底部。
    std::vector<cv::Point2f> ground{{roi.x + (roi.width - 1) * 0.5f,
                                   roi.y + (roi.height - 1) * 0.25f},
                                  {roi.x + (roi.width - 1) * 0.5f,
                                   static_cast<float>(roi.y + roi.height - 1)}};
    double denominators[2];
    for (int i = 0; i < 2; ++i)
        denominators[i] = h.at<double>(2, 0) * ground[i].x +
                          h.at<double>(2, 1) * ground[i].y + h.at<double>(2, 2);
    if (!std::isfinite(denominators[0]) || !std::isfinite(denominators[1]) ||
        denominators[0] * denominators[1] <= 0)
        return;
    cv::perspectiveTransform(ground, ground, h);
    const double length = ground[1].y - ground[0].y;
    if (!std::isfinite(length) || !std::isfinite(ground[1].x) || length <= 0)
        return;

    // 两个方向用同一地面比例，避免把俯视赛道横向拉伸。
    const double scale = (size.height - 1) / length;
    const cv::Mat viewport = (cv::Mat_<double>(3, 3) <<
        scale, 0, (size.width - 1) * 0.5 - scale * ground[1].x,
        0, scale, -scale * ground[0].y,
        0, 0, 1);
    cv::Mat bird, color;
    cv::warpPerspective(gray, bird, viewport * h, size, cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::cvtColor(bird, color, cv::COLOR_GRAY2BGR);
    cv::rectangle(color, cv::Rect(0, 0, size.width, size.height), cv::Scalar(255, 255, 0));
    cv::putText(color, "IPM", {2, 6}, cv::FONT_HERSHEY_SIMPLEX, 0.18,
                cv::Scalar(0, 255, 255), 1);
    color.copyTo(overlay(cv::Rect(overlay.cols - size.width, 0, size.width, size.height)));
}
}
