#include "vision_guidance.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace vision
{
void draw_guidance_path(cv::Mat& image,
                        const std::vector<cv::Point2f>& left,
                        const std::vector<cv::Point2f>& right, const RoadTrace& observed,
                        const CrossStraightPath& cross, const GuidancePath& guidance)
{
    const int target_y = guidance.result.target_y;
    if (image.empty() || image.type() != CV_8UC3 || target_y < 0 || target_y >= image.rows) return;
    const auto draw = [&](const auto& points, const cv::Scalar& color)
    {
        std::vector<cv::Point> pixels;
        pixels.reserve(points.size());
        for (const auto& p : points)
        {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
                p.x < 0 || p.x >= image.cols || p.y < 0 || p.y >= image.rows) return;
            cv::Point pixel(static_cast<int>(std::lround(p.x)),
                            static_cast<int>(std::lround(p.y)));
            if (pixel.y < target_y)
            {
                if (!pixels.empty())
                {
                    auto previous = pixels.back();
                    if (cv::clipLine(cv::Rect(0, target_y, image.cols, image.rows - target_y),
                                     previous, pixel)) pixels.push_back(pixel);
                }
                break;
            }
            pixels.push_back(pixel);
            if (pixel.y == target_y) break;
        }
        if (pixels.size() > 1) cv::polylines(image, pixels, false, color, 1, cv::LINE_8);
    };
    if (guidance.result.valid && guidance.result.source == PathSource::CrossStraight)
    {
        draw(cross.trace.left, cv::Scalar(255, 0, 255));
        draw(cross.trace.right, cv::Scalar(255, 255, 0));
    }
    else
    {
        draw(left, cv::Scalar(255, 0, 255));
        draw(right, cv::Scalar(255, 255, 0));
    }
    if (!guidance.result.valid) return;
    const cv::Scalar green(0, 255, 0);
    switch (guidance.result.source)
    {
    case PathSource::ObservedPair: draw(observed.center, green); break;
    case PathSource::CrossStraight: draw(cross.trace.center, green); break;
    default: return;
    }
}

GuidancePath select_guidance_path(
    const cv::Mat& binary, const StartLine& start, const RoadTrace& observed,
    const CrossStraightPath& cross, const DebugConfig& config,
    std::uint64_t frame, std::uint64_t timestamp, int top_y)
{
    GuidancePath output;
    output.result.frame = frame; output.result.timestamp_ms = timestamp;
    if (binary.type() != CV_8UC1 || binary.size() != cv::Size(320, 240) ||
        !valid_debug_config(config, binary.rows) || !start.valid || top_y < 0 ||
        start.y < top_y || start.y >= binary.rows || start.y - config.lookahead < top_y)
    { output.reason = "BAD_INPUT"; return output; }
    output.result = select_cross_result(cross, observed, start, config, binary.cols, frame, timestamp);
    if (output.result.source == PathSource::CrossStraight)
        output.reason = cross.reason == CrossReason::UpperExtension ? "CROSS_EXIT" : "CROSS_4PT";
    else if (cross.reason == CrossReason::BadInput || cross.reason == CrossReason::BadGeometry ||
             (cross.candidate && output.result.target_y <= cross.entry_y))
        output.reason = "CROSS_WAIT";
    else
        output.reason = output.result.valid ? "OBSERVED_PAIR" : "NO_PAIR";
    return output;
}
}
