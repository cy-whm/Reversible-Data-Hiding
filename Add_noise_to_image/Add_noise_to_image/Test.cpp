#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <filesystem>

namespace fs = std::filesystem;


// ==================== 噪声类型枚举 ====================
enum NoiseType {
    GAUSSIAN_NOISE,
    SALT_PEPPER_NOISE
};

// ==================== 添加高斯噪声 ====================
cv::Mat addGaussianNoise(const cv::Mat& src, double mean = 0.0, double stddev = 15.0)
{
    cv::Mat noise(src.size(), src.type());
    cv::randn(noise, cv::Scalar::all(mean), cv::Scalar::all(stddev));  // 生成高斯噪声
    cv::Mat dst;
    cv::add(src, noise, dst, cv::noArray(), src.type());
    cv::Mat dst_clipped;
    cv::threshold(dst, dst_clipped, 255, 255, cv::THRESH_TRUNC);
    cv::threshold(dst_clipped, dst_clipped, 0, 0, cv::THRESH_TOZERO);
    dst_clipped.convertTo(dst_clipped, CV_8UC3);
    return dst_clipped;
}

// ==================== 添加椒盐噪声 ====================
cv::Mat addSaltPepperNoise(const cv::Mat& src, double prob = 0.01)
{
    cv::Mat dst = src.clone();
    int num_noise = static_cast<int>(prob * src.rows * src.cols);

    for (int i = 0; i < num_noise; ++i) {
        int r = rand() % src.rows;
        int c = rand() % src.cols;
        int ch = rand() % 3;
        if (rand() % 2)
            dst.at<cv::Vec3b>(r, c)[ch] = 255;  // salt
        else
            dst.at<cv::Vec3b>(r, c)[ch] = 0;    // pepper
    }
    return dst;
}


int main()
{
    std::string img_path = "D:\\Thesis_picture\\airplane\\Airplane_color.tiff";

    cv::Mat img = cv::imread(img_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "无法读取图像: " << img_path << std::endl;
        return -1;
    }

    int use = 0;


    NoiseType noise_type = GAUSSIAN_NOISE; // 或 SALT_PEPPER_NOISE
    cv::Mat noisy_img;
    if (noise_type == GAUSSIAN_NOISE)
        noisy_img = addGaussianNoise(img, 0.0, 20.0);
    else
        noisy_img = addSaltPepperNoise(img, 0.02);


    if (use == 0)
    {
        size_t dot_position = img_path.find_last_of('.');
        size_t slash_position = img_path.find_last_of('/\\');
        std::string file_path(img_path.substr(0, slash_position));
        std::string file_name = img_path.substr(slash_position + 1, dot_position - slash_position - 1) + "_noise" + ".jpg";
        std::string out_fullpath = file_path + "\\" + file_name;
        bool ok = cv::imwrite(out_fullpath, noisy_img);
        if (!ok) std::cerr << "保存失败: " << out_fullpath << std::endl;
    }
    else
    {
        fs::path in_path(img_path);
        fs::path out_path = in_path.parent_path() / (in_path.stem().string() + "_noise.jpg");
        //fs::path out_path = in_path.parent_path() / (in_path.stem().string() + "_noise" + in_path.extension().string());
        bool ok = cv::imwrite(out_path.string(), noisy_img);
        if (!ok) std::cerr << "保存失败: " << out_path << std::endl;
    }


    return 0;
}
