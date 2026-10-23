#include "vision.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <algorithm>
#include <limits>

namespace vision
{
// 地面坐标：X向右、Y向下，原点在矩形远左角。
cv::Mat make_ground_homography(
    const std::vector<cv::Point2f>& image_corners,
    float width_mm,
    float length_mm,
    cv::Size image_size)
        {
            if (image_corners.size() != 4 ||
                image_size.width < 2 || image_size.height < 2 ||
                !std::isfinite(width_mm) || !std::isfinite(length_mm) ||
                width_mm <= 0 || length_mm <= 0)
            {
                return {};
            }

            // 检查图像点是否有限且位于原图范围内。
            for (const auto& p : image_corners)
            {
                if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
                    p.x < 0 || p.y < 0 ||
                    p.x > image_size.width - 1 ||
                    p.y > image_size.height - 1)
                {
                    return {};
                }
            }

            // 拒绝交叉、反序或过小的四边形。
            // 320参考100像素²，160原生25像素²；只是退化保护，不是地面尺寸。
            if (!cv::isContourConvex(image_corners) ||
                cv::contourArea(image_corners, true) < (image_size == cv::Size(160,120) ? 25.0 : 100.0))
            {
                return {};
            }

            // 与图像四点一一对应的地面坐标。
            const std::vector<cv::Point2f> ground_corners = {
                {0.0f, 0.0f},
                {width_mm, 0.0f},
                {width_mm, length_mm},
                {0.0f, length_mm}
            };

            const cv::Mat H =
                cv::getPerspectiveTransform(image_corners, ground_corners);

            if (!cv::checkRange(H) ||
                std::abs(cv::determinant(H)) < 1e-12)
            {
                return {};
            }

            return H;
        }

// 原图边界像素 → 地面毫米坐标，保留输入顺序。
std::vector<cv::Point2f> project_border_to_ground(
    const BorderTrace& border,
    const cv::Mat& H,
    const cv::Rect& valid_roi,
    cv::Size image_size)
            {
                if (border.points.empty() ||
                    border.stop_reason == BorderStopReason::InvalidSeed ||
                    H.rows != 3 || H.cols != 3 || H.type() != CV_64FC1 ||
                    !cv::checkRange(H) ||
                    image_size.width < 2 || image_size.height < 2 ||
                    valid_roi.x < 0 || valid_roi.y < 0 ||
                    valid_roi.width < 1 || valid_roi.height < 1 ||
                    valid_roi.x > image_size.width - valid_roi.width ||
                    valid_roi.y > image_size.height - valid_roi.height)
                    return {};

                // 用ROI底边中点统一矩阵的符号和尺度。
                const double rx = valid_roi.x + (valid_roi.width - 1) * 0.5;
                const double ry = static_cast<double>(valid_roi.y)
                                + valid_roi.height - 1;

                const double* h = H.ptr<double>(2);

                const double reference_w = h[0] * rx + h[1] * ry + h[2];
                const double reference_scale =
                    std::abs(h[0] * rx) + std::abs(h[1] * ry) + std::abs(h[2]);

                if (!std::isfinite(reference_w) ||
                    !std::isfinite(reference_scale) ||
                    reference_scale == 0 ||
                    std::abs(reference_w) <= 1e-9 * reference_scale)
                    return {};

                const cv::Mat normalized = H / reference_w;

                if (!cv::checkRange(normalized))
                    return {};

                const double determinant = cv::determinant(normalized);

                if (!std::isfinite(determinant) || determinant == 0)
                    return {};

                std::vector<cv::Point2f> pixels;
                const std::size_t count = observed_border_size(border);
                pixels.reserve(count);

                const double* n = normalized.ptr<double>(2);

                for (std::size_t i = 0; i < count; ++i)
                {
                    const auto& p = border.points[i];
                    if (!valid_roi.contains(p))
                        break;

                    const double w = n[0] * p.x + n[1] * p.y + n[2];

                    // ponytail: 仅数值/同侧保护；最远有效地面范围须另外实测。
                    if (!std::isfinite(w) || w <= 1e-6)
                        break;

                    pixels.emplace_back(
                        static_cast<float>(p.x),
                        static_cast<float>(p.y));
                }

                if (pixels.empty())
                    return {};

                std::vector<cv::Point2f> ground;
                cv::perspectiveTransform(pixels, ground, normalized);

                for (std::size_t i = 0; i < ground.size(); ++i)
                {
                    if (!std::isfinite(ground[i].x) ||
                        !std::isfinite(ground[i].y))
                    {
                        ground.resize(i);
                        break;
                    }
                }

                return ground;
            }
namespace
{
// 共享地面边界/中线的弧长采样；不沿用像素轮廓“单步<=sqrt(2)”的假设。
std::vector<cv::Point2f> resample_ground(
    const std::vector<cv::Point2f>& points, float spacing)
    {
        if (points.empty() || !std::isfinite(spacing) || spacing < 1.0f)
            return {};
        std::vector<double> distance(points.size(), 0.0);
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            if (!std::isfinite(points[i].x) || !std::isfinite(points[i].y)) return {};
            if (i > 0)
                distance[i] = distance[i - 1] + std::hypot(
                    static_cast<double>(points[i].x) - points[i - 1].x,
                    static_cast<double>(points[i].y) - points[i - 1].y);
        }
        const double total = distance.back();
        // ponytail: 512点限制每帧开销；超过范围先缩小可信ROI，不桥接/抽稀未知远场。
        if (!std::isfinite(total) || total / spacing > 511.0) return {};
        std::vector<cv::Point2f> result{points.front()};
        std::size_t segment = 1;
        for (double target = spacing; target < total - 1e-5; target += spacing)
        {
            while (segment < distance.size() && distance[segment] < target) ++segment;
            if (segment == distance.size()) return {};
            const double length = distance[segment] - distance[segment - 1];
            if (length <= 0) return {};
            const double ratio = (target - distance[segment - 1]) / length;
            const auto& a = points[segment - 1];
            const auto& b = points[segment];
            result.emplace_back(
                static_cast<float>(a.x + ratio * (static_cast<double>(b.x) - a.x)),
                static_cast<float>(a.y + ratio * (static_cast<double>(b.y) - a.y)));
        }
        if (cv::norm(result.back() - points.back()) > 1e-4)
            result.push_back(points.back());
        return result;
    }
}

std::vector<cv::Point2f> process_ground_border(
    const std::vector<cv::Point2f>& points_mm, float spacing_mm, int filter_window)
    {
        if (filter_window < 1 || filter_window > 31 || filter_window % 2 == 0)
            return {};
        auto sampled = resample_ground(points_mm, spacing_mm);
        if (sampled.size() < 2) return sampled;
        cv::Mat filtered;
        cv::blur(cv::Mat(sampled), filtered, cv::Size(1, filter_window),
                 cv::Point(-1, -1), cv::BORDER_REPLICATE);
        filtered.copyTo(sampled);
        sampled.front() = points_mm.front();
        sampled.back() = points_mm.back();
        return resample_ground(sampled, spacing_mm);
    }

std::vector<cv::Point2f> make_ground_centerline(
    const std::vector<cv::Point2f>& border_mm, float road_width_mm,
    bool left_side, float spacing_mm, int tangent_gap)
    {
        if (border_mm.size() < 3 || border_mm.size() > 512 ||
            !std::isfinite(road_width_mm) || road_width_mm <= 0 ||
            !std::isfinite(spacing_mm) || spacing_mm < 1.0f ||
            tangent_gap < 1 || static_cast<std::size_t>(tangent_gap) >= border_mm.size())
            return {};
        for (const auto& p : border_mm)
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) return {};
        const auto gap = static_cast<std::size_t>(tangent_gap);
        std::vector<cv::Point2f> center;
        center.reserve(border_mm.size());
        for (std::size_t i = 0; i < border_mm.size(); ++i)
        {
            const auto& a = border_mm[i > gap ? i - gap : 0];
            const auto& b = border_mm[i + std::min(gap, border_mm.size() - 1 - i)];
            const double dx = static_cast<double>(b.x) - a.x;
            const double dy = static_cast<double>(b.y) - a.y;
            const double length = std::hypot(dx, dy);
            if (!std::isfinite(length) || length < 1e-4) break;
            const double offset = (left_side ? 1.0 : -1.0) * road_width_mm / (2 * length);
            const double x = border_mm[i].x - dy * offset;
            const double y = border_mm[i].y + dx * offset;
            if (!std::isfinite(x) || !std::isfinite(y) ||
                std::abs(x) > std::numeric_limits<float>::max() ||
                std::abs(y) > std::numeric_limits<float>::max()) break;
            const cv::Point2f p(static_cast<float>(x), static_cast<float>(y));
            // 偏移后不能沿原边界切向倒走，否则可能是过紧曲率或法线退化。
            if (!center.empty() &&
                (static_cast<double>(p.x) - center.back().x) * dx +
                (static_cast<double>(p.y) - center.back().y) * dy <= 0)
                break;
            center.push_back(p);
        }
        return center.size() >= 3 ? resample_ground(center, spacing_mm) :
                                   std::vector<cv::Point2f>{};
    }

std::vector<cv::Point2f> ground_path_to_image(
    const std::vector<cv::Point2f>& points_mm, const cv::Mat& ground_to_image,
    cv::Size image_size)
    {
        if (points_mm.empty() || points_mm.size() > 512 ||
            image_size.width < 2 || image_size.height < 2 ||
            ground_to_image.rows != 3 || ground_to_image.cols != 3 ||
            ground_to_image.type() != CV_64FC1 || !cv::checkRange(ground_to_image))
            return {};
        const auto& first = points_mm.front();
        if (!std::isfinite(first.x) || !std::isfinite(first.y)) return {};
        const double* h = ground_to_image.ptr<double>(2);
        const double reference = h[0]*first.x + h[1]*first.y + h[2];
        const double scale = std::abs(h[0]*first.x)+std::abs(h[1]*first.y)+std::abs(h[2]);
        if (!std::isfinite(reference) || !std::isfinite(scale) || scale == 0 ||
            std::abs(reference) <= 1e-9*scale) return {};
        const cv::Mat normalized = ground_to_image / reference;
        if (!cv::checkRange(normalized)) return {};
        const double determinant = cv::determinant(normalized);
        if (!std::isfinite(determinant) || determinant == 0) return {};
        const double* n = normalized.ptr<double>(2);
        std::vector<cv::Point2f> prefix;
        for (const auto& p : points_mm)
        {
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) break;
            const double w = n[0]*p.x+n[1]*p.y+n[2];
            if (!std::isfinite(w) || w <= 1e-6) break;
            prefix.push_back(p);
        }
        if (prefix.empty()) return {};
        std::vector<cv::Point2f> image;
        cv::perspectiveTransform(prefix, image, normalized);
        // 法线偏移可能把最近端移到画面下方；仅这段前缀可裁掉，不能跳过侧向/远端出界。
        std::size_t begin = 0;
        while (begin < image.size() && std::isfinite(image[begin].x) && std::isfinite(image[begin].y) &&
               image[begin].x >= 0 && image[begin].x <= image_size.width - 1 &&
               image[begin].y > image_size.height - 1) ++begin;
        for (std::size_t i = begin; i < image.size(); ++i)
            if (!std::isfinite(image[i].x) || !std::isfinite(image[i].y) ||
                image[i].x < 0 || image[i].y < 0 ||
                image[i].x > image_size.width - 1 || image[i].y > image_size.height - 1)
            {
                image.resize(i);
                break;
            }
        image.erase(image.begin(), image.begin() + begin);
        return image;
    }
}
