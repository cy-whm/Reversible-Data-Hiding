#include <opencv2/opencv.hpp>
#include <array>
#include <vector>
#include <unordered_map>
#include <map>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <cstdint>   // 建议补上，定义 uint64_t

namespace fs = std::filesystem;

int calculate_prediction_error(const cv::Mat& img,
    int ch, int row, int col,
    const std::vector<int>& coes) {
    CV_Assert(img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < img.channels());
    CV_Assert(1 <= row && row < img.rows - 1);
    CV_Assert(1 <= col && col < img.cols - 1);

    const int cur = img.at<cv::Vec3b>(row, col)[ch];
    const int U = img.at<cv::Vec3b>(row - 1, col)[ch];
    const int L = img.at<cv::Vec3b>(row, col - 1)[ch];
    const int D = img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = img.at<cv::Vec3b>(row, col + 1)[ch];
    const int RD = img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    std::array<int, 2> preds{};
    int med = 0;
    if (RD >= std::max(D, R))       med = std::min(D, R);
    else if (RD <= std::min(D, R))  med = std::max(D, R);
    else                            med = D + R - RD;
    preds[0] = med;
    preds[1] = (U + L + D + R) / 4;     // Rhombus

    int predicted_value = 0;
    if (!coes.empty()) {
        const int c0 = coes[0];
        const int c1 = (coes.size() > 1 ? coes[1] : 0);
        predicted_value = c0 * preds[0] + c1 * preds[1];
    }
    return cur - predicted_value;
}

int main() {
    const std::string img_path = "D:\\Thesis_picture\\coast_cropped.png";
    cv::Mat img = cv::imread(img_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "读取图像失败！\n";
        return EXIT_FAILURE;
    }

    std::vector<int> coes{ 2, -1 };
    std::unordered_map<int, uint64_t> hist;

    for (int ch = 0; ch < img.channels(); ++ch) {
        for (int layer = 0; layer < 2; ++layer) {
            for (int y = 1; y < img.rows - 1; ++y) {
                for (int x = 1; x < img.cols - 1; ++x) {
                    if (((y + x) & 0x01) != layer) continue;
                    const int pe = calculate_prediction_error(img, ch, y, x, coes);
                    ++hist[pe];
                }
            }
            break;
        }
        break;
    }

    fs::path out = fs::current_path() / (fs::path(img_path).stem().string() + "_BGR_allLayers_pe_hist.csv");


    std::map<int, uint64_t> ordered(hist.begin(), hist.end());  // 升序
    std::ofstream ofs(out, std::ios::binary);
    if (!ofs) {
        std::cerr << "导出CSV失败：" << out << "\n";
        return EXIT_FAILURE;
    }
    ofs << "error,count\n";
    for (const auto& [err, cnt] : ordered) {
        ofs << err << "," << cnt << "\n";
    }
    std::cout << "已导出：" << out << "\n";
    return EXIT_SUCCESS;
}