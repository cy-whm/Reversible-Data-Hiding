#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cstdint>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

int main() {
    std::string img_path = "D:\\Thesis_picture\\Airplane_color.tiff";
    cv::Mat img = cv::imread(img_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "读取图像失败！" << std::endl;
        return EXIT_FAILURE;
    }
    if (img.type() != CV_8UC3) {
        std::cerr << "图像类型不是 CV_8UC3，当前 type=" << img.type() << std::endl;
        return EXIT_FAILURE;
    }

    // OpenCV 为 BGR 顺序；这里给出 5 个阈值档位
    enum thres { th1 = 48, th2 = 94, th3 = 145, th4 = 198, th5 = 255 };
    int threshold = th2;   // 需要的话可改为 th2/th3...

    // 需要修改的像素数量上限

    int modified = 0;
    bool done = false;

    for (int y = 0; y < img.rows && !done; ++y) {
        for (int x = 0; x < img.cols && !done; ++x) {
            cv::Vec3b& pix = img.at<cv::Vec3b>(y, x);
            // B,G,R
            const double B = static_cast<double>(pix[0]);
            const double G = static_cast<double>(pix[1]);
            const double R = static_cast<double>(pix[2]);

            // 亮度（BT.601，对 BGR）
            const double Y = 0.114 * B + 0.587 * G + 0.299 * R;

            //if (Y < threshold) {
            //    // 每个通道减 1，使用饱和避免下溢
            //    pix[0] = cv::saturate_cast<uchar>(static_cast<int>(pix[0]) + 20);
            //    pix[1] = cv::saturate_cast<uchar>(static_cast<int>(pix[1]) + 20);
            //    pix[2] = cv::saturate_cast<uchar>(static_cast<int>(pix[2]) + 20);
            //    ++modified;
            //}

            pix[0] = cv::saturate_cast<uchar>(static_cast<int>(pix[0]) + 5);
            //pix[1] = cv::saturate_cast<uchar>(static_cast<int>(pix[1]) + 5);
            //pix[2] = cv::saturate_cast<uchar>(static_cast<int>(pix[2]) + 5);
            ++modified;
        }
    }

    // 组织输出文件名：<输入名stem>_th<阈值>_mod<修改数>.png，保存到当前工作目录
    fs::path in(img_path);
    fs::path out = fs::current_path()
        / (in.stem().string() + "B" + std::to_string(threshold)
            + "_mod" + std::to_string(modified) + ".png");

    if (!cv::imwrite(out.string(), img)) {
        std::cerr << "写出图像失败：" << out << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << "完成：修改像素数 = " << modified
        << "，阈值 = " << threshold << "\n"
        << "输出路径：" << out << std::endl;

    return EXIT_SUCCESS;
}
