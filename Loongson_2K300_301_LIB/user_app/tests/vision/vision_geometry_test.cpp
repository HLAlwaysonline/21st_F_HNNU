#include "vision.hpp"
#include <cassert>
#include <iostream>
#include <cmath>
#include <limits>

int main()
{
    // 当前生产A4标定：明确160×120坐标及297×210mm方向，防止沿用旧尺寸。
    std::vector<cv::Point2f> a4_corners;
    for (const auto& p : board::kGroundImageCorners) a4_corners.emplace_back(p[0], p[1]);
    assert(board::kGroundWidthMm == 297 && board::kGroundLengthMm == 210);
    const auto a4_H = vision::make_ground_homography(a4_corners,
        board::kGroundWidthMm, board::kGroundLengthMm, {160,120});
    assert(!a4_H.empty());
    std::vector<cv::Point2f> a4_ground, a4_returned;
    cv::perspectiveTransform(a4_corners, a4_ground, a4_H);
    const std::vector<cv::Point2f> a4_expected{{0,0},{297,0},{297,210},{0,210}};
    for (std::size_t i=0;i<a4_ground.size();++i)
        assert(cv::norm(a4_ground[i]-a4_expected[i]) < 0.01);
    // 实际处理ROI均在同一地面半平面，正反投影保留原图而非裁切后坐标。
    const std::vector<cv::Point2f> roi_pixels{{0,25},{159,25},{159,92},{0,92},{79.5f,43}};
    std::vector<cv::Point2f> roi_ground;
    cv::perspectiveTransform(roi_pixels, roi_ground, a4_H);
    cv::perspectiveTransform(roi_ground, a4_returned, a4_H.inv());
    for (std::size_t i=0;i<roi_pixels.size();++i)
    {
        assert(cv::norm(a4_returned[i]-roi_pixels[i]) < 0.01);
        const auto& p=roi_pixels[i];
        const double denominator=a4_H.at<double>(2,0)*p.x+a4_H.at<double>(2,1)*p.y+a4_H.at<double>(2,2);
        const double near=a4_H.at<double>(2,0)*79.5+a4_H.at<double>(2,1)*92+a4_H.at<double>(2,2);
        assert(std::isfinite(denominator) && denominator*near>0);
    }
    // 合成测试数据，不是本车实际标定参数！
    const std::vector<cv::Point2f> source = {
        {100, 80},
        {220, 80},
        {260, 200},
        {60, 200}
    };

    const auto H = vision::make_ground_homography(
        source, 200.0f, 125.0f);

    assert(!H.empty());

    std::vector<cv::Point2f> mapped;
    cv::perspectiveTransform(source, mapped, H);

    const std::vector<cv::Point2f> expected = {
        {0, 0},
        {200, 0},
        {200, 125},
        {0, 125}
    };

    assert(mapped.size() == expected.size());

    for (std::size_t i = 0; i < mapped.size(); ++i)
    {
        assert(cv::norm(mapped[i] - expected[i]) < 0.01);
    }

    assert(vision::make_ground_homography({}, 200, 125).empty());
    assert(vision::make_ground_homography(source, 0, 125).empty());



        // 实拍标定数据：320×240、已纠正方向，摄像头安装姿态固定。
    // 四点顺序：远左、远右、近右、近左。
    const std::vector<cv::Point2f> measured_corners = {
        {134.49f, 125.89f},
        {177.63f, 124.57f},
        {184.23f, 148.47f},
        {129.40f, 151.15f}
    };

    const auto ground_H = vision::make_ground_homography(
        measured_corners, 200.0f, 125.0f);

    assert(!ground_H.empty());

    // 同一照片中未参与四点求解的内部角点，单位：原图像素。
    const std::vector<cv::Point2f> check_pixels = {
        {144.75f, 134.28f},
        {156.65f, 133.81f},
        {168.41f, 133.37f},
        {157.06f, 144.10f}
    };

    // 上面四个内部角点应对应的地面坐标，单位：毫米。
    const std::vector<cv::Point2f> check_expected = {
        {50.0f, 50.0f},
        {100.0f, 50.0f},
        {150.0f, 50.0f},
        {100.0f, 100.0f}
    };

    std::vector<cv::Point2f> check_ground;

    cv::perspectiveTransform(
        check_pixels, check_ground, ground_H);

    assert(check_ground.size() == check_expected.size());

    for (std::size_t i = 0; i < check_ground.size(); ++i)
    {
        const double error_mm = cv::norm(
            check_ground[i] - check_expected[i]);

        std::cout << "[ground] point=" << i
                  << " mapped=" << check_ground[i]
                  << " error_mm=" << error_mm << '\n';

        // ponytail: 3mm仅作本张棋盘内部初检；全赛道另做独立验证。
        assert(error_mm < 3.0);
    }
        // 测试区域：x=0～319，y=60～189；不是全赛道精度验收范围。
    const cv::Rect projection_roi(0, 60, 320, 130);

    vision::BorderTrace sample_border;
    sample_border.stop_reason = vision::BorderStopReason::ReachedLimit;
    sample_border.points = {{160, 150}, {160, 149}, {160, 148}};

    const auto ground_border = vision::project_border_to_ground(
        sample_border, ground_H, projection_roi);

    assert(ground_border.size() == 3);

    // 首次无效侧方采样之后的点不参与地面投影，不能跳过后续接回。
    sample_border.invalid_samples = 1;
    sample_border.invalid_side_indices = {1};
    const auto observed_ground = vision::project_border_to_ground(
        sample_border, ground_H, projection_roi);
    assert(observed_ground.size() == 1 && observed_ground.front() == ground_border.front());
    sample_border.invalid_side_indices = {0};
    assert(vision::project_border_to_ground(sample_border, ground_H, projection_roi).empty());
    sample_border.invalid_samples = 0;
    sample_border.invalid_side_indices.clear();

    // 当前ground_H下的数值参考，单位毫米，不是额外实测点。
    const std::vector<cv::Point2f> projection_expected = {
        {109.5251f, 126.3792f},
        {109.7533f, 122.3665f},
        {109.9856f, 118.2828f}
    };

    const auto scaled_border = vision::project_border_to_ground(
        sample_border, ground_H * -1e-12, projection_roi);

    assert(scaled_border.size() == ground_border.size());

    for (std::size_t i = 0; i < ground_border.size(); ++i)
    {
        assert(cv::norm(
            ground_border[i] - projection_expected[i]) < 0.01);

        assert(cv::norm(
            ground_border[i] - scaled_border[i]) < 0.01);
    }

    // 中间点越界：只保留第一个，不能接回第三个点。
    sample_border.points = {{160, 150}, {320, 149}, {160, 148}};

    assert(vision::project_border_to_ground(
        sample_border, ground_H, projection_roi).size() == 1);

    assert(vision::project_border_to_ground(
        vision::BorderTrace{}, ground_H, projection_roi).empty());

    assert(vision::project_border_to_ground(
        sample_border, cv::Mat(), projection_roi).empty());

    assert(vision::project_border_to_ground(
        sample_border, ground_H, cv::Rect()).empty());

    // 构造分母为y-100的测试矩阵，验证地平线保护。
    cv::Mat horizon_H = cv::Mat::eye(3, 3, CV_64F);
    horizon_H.at<double>(2, 1) = 1.0;
    horizon_H.at<double>(2, 2) = -100.0;

    sample_border.points = {{10, 150}, {10, 100}, {10, 90}};

    assert(vision::project_border_to_ground(
        sample_border, horizon_H, projection_roi).size() == 1);

    // 即使没恰好落在零点，也不能跨到地平线另一侧。
    sample_border.points = {{10, 150}, {10, 90}};

    assert(vision::project_border_to_ground(
        sample_border, horizon_H, projection_roi).size() == 1);

    std::cout << "PASS: border-to-ground projection\n";
    std::cout << "PASS: image-to-ground homography\n";

    // 以下400mm是合成道路宽度，不是本车赛道实测值。
    const std::vector<cv::Point2f> sparse = {
        {-200,300},{-200,299},{-200,245},{-200,100},{-200,-200}
    };
    const auto ground_path = vision::process_ground_border(sparse);
    assert(ground_path.size() == 26);
    for (std::size_t i = 0; i < ground_path.size(); ++i)
        assert(cv::norm(ground_path[i] - cv::Point2f(-200,300-20*static_cast<int>(i))) < 1e-4);
    auto other_side = ground_path;
    for (auto& p : other_side) p.x = 200;
    const auto from_left = vision::make_ground_centerline(ground_path,400,true);
    const auto from_right = vision::make_ground_centerline(other_side,400,false);
    assert(from_left.size() == ground_path.size() && from_left == from_right);
    for (const auto& p : from_left) assert(std::abs(p.x) < 1e-4);
    // 445mm必须偏移222.5mm；输入点仍为合成直线，仅核对单位与法线符号。
    const auto measured_width_candidate = vision::make_ground_centerline(ground_path,445,true);
    assert(!measured_width_candidate.empty());
    assert(std::abs(measured_width_candidate.front().x-22.5f) < 1e-4);

    std::vector<cv::Point2f> inner, outer, too_tight;
    for (int i = 0; i <= 360; ++i)
    {
        const double angle = i * 3.14159265358979323846 / 360;
        inner.emplace_back(300*std::cos(angle),-300*std::sin(angle));
        outer.emplace_back(700*std::cos(angle),-700*std::sin(angle));
        too_tight.emplace_back(100*std::cos(angle),-100*std::sin(angle));
    }
    for (const bool left_side : {true,false})
    {
        const auto edge = vision::process_ground_border(left_side ? inner : outer,20,1);
        const auto center = vision::make_ground_centerline(edge,400,left_side);
        assert(center.size() > 60 && center.front().x > 490 && center.back().x < -490);
        bool returning = false;
        for (std::size_t i = 0; i < center.size(); ++i)
        {
            assert(std::abs(cv::norm(center[i])-500) < 5);
            if (i > 0) returning = returning || center[i].y > center[i-1].y;
        }
        assert(returning); // 180度折返保留，不能按Y方向删除。
    }
    assert(vision::make_ground_centerline(
        vision::process_ground_border(too_tight,20,1),400,false).empty());
    assert(vision::process_ground_border({{1,2},{1,2},{1,2}}).size() == 1);
    assert(vision::process_ground_border({}).empty());
    assert(vision::process_ground_border(sparse,0).empty());
    assert(vision::process_ground_border(sparse,20,4).empty());
    assert(vision::process_ground_border({{0,0},{0,-1000000}}).empty());
    assert(vision::process_ground_border({{0,0},{0,std::numeric_limits<float>::quiet_NaN()}}).empty());
    assert(vision::make_ground_centerline(ground_path,0,true).empty());
    assert(vision::make_ground_centerline(ground_path,400,true,20,0).empty());
    assert(vision::make_ground_centerline({{1,1},{1,1},{1,1}},400,true).empty());
    assert(vision::make_ground_centerline(ground_path,std::numeric_limits<float>::infinity(),true).empty());
    assert(vision::make_ground_centerline(ground_path,445,true,0).empty());

    // 仅为候选可视化的逆投影；矩阵符号/尺度变化不能改变图像位置。
    const cv::Mat image_H = ground_H.inv();
    const auto image_path = vision::ground_path_to_image(ground_border,image_H);
    const auto scaled_image_path = vision::ground_path_to_image(ground_border,image_H*-1e-12);
    assert(image_path.size() == 3 && scaled_image_path.size() == 3);
    for (std::size_t i = 0; i < image_path.size(); ++i)
    {
        assert(cv::norm(image_path[i]-cv::Point2f(160,150-static_cast<int>(i))) < 0.001);
        assert(cv::norm(image_path[i]-scaled_image_path[i]) < 0.001);
    }
    const cv::Mat identity = cv::Mat::eye(3,3,CV_64F);
    // 法线近端可在车后（画面下方）；只裁掉这种前缀，进入画面后出界仍终止。
    const auto bottom_clip = vision::ground_path_to_image({{160,280},{161,245},{162,230},{163,200}},identity);
    assert(bottom_clip.size() == 2 && bottom_clip.front() == cv::Point2f(162,230));
    assert(vision::ground_path_to_image({{160,280},{162,230},{163,250},{164,200}},identity).size() == 1);
    assert(vision::ground_path_to_image({{-1,280},{162,230}},identity).empty());
    assert(vision::ground_path_to_image({{10,20},{320,20},{10,19}},identity).size() == 1);
    assert(vision::ground_path_to_image({{-1,20},{10,20}},identity).empty());
    assert(vision::ground_path_to_image({{10,20}},cv::Mat()).empty());
    assert(vision::ground_path_to_image({},identity).empty());
    assert(vision::ground_path_to_image({{10,20}},cv::Mat::zeros(3,3,CV_64F)).empty());
    assert(vision::ground_path_to_image({{10,20}},identity,cv::Size(1,240)).empty());
    assert(vision::ground_path_to_image({{10,20},{10,std::numeric_limits<float>::quiet_NaN()},{10,19}},identity).size() == 1);
    cv::Mat image_horizon = identity.clone();
    image_horizon.at<double>(2,1) = 1;
    image_horizon.at<double>(2,2) = -10;
    assert(vision::ground_path_to_image({{10,30},{10,10},{10,5}},image_horizon).size() == 1);
    std::cout << "PASS: millimeter resampling and single-border normal candidates\n";
}
