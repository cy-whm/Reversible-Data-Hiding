#pragma once

#include <iostream>
#include <opencv2/opencv.hpp>
#include <zlib.h>
#include <random>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <queue>
#include <array>
#include <unordered_map>
#include <limits>
#include <Eigen/Dense>

#define SAFE_ROW 3
#define SAFE_COL 3

namespace fs = std::filesystem;

class RDH_wang {
public:
    RDH_wang(const cv::Mat& original_img, int payload = 10000)
        : _payload(payload)
        ,_orig(original_img.clone())
        ,_img(_orig.clone())
        ,_marking(_orig.clone())
    {}

    // 状态重置
    inline void reset_work() { _orig.copyTo(_img); }
    inline void save_progress() { _img.copyTo(_marking); }
    inline void reset_progress() { _marking.copyTo(_img); }
    inline void reset_bits() { _bits = _bits_master; }
    inline void reset_load_of_layer(std::queue<int>& embed_capacity) { embed_capacity = _load_of_layer_orig; }
    inline void reset_histogram() { _hist.clear(); }
    inline void reset_aux() { _aux.clear(); }
    inline cv::Mat& get_img() { return _img; }

    // 载荷生成与分配
    void generate_random_bits();
    void allocate_payload(const std::array<double, 3>& p);
    void extract_half_capacity(std::queue<int>& out, int ch, int layer);

    // 位置图与阈值图
    std::vector<int> location_map_all_function(int channel, int layer);

    // 位打包/提取与压缩
    template<typename T>
    std::vector<unsigned char> PACK_BIT(const std::vector<T>& data, int bit_width) {
        // 将 data 中每个元素的低 bit_width 位以 LSB-first 顺序打包成字节流
        std::vector<unsigned char> sequence;
        sequence.reserve((static_cast<int>(data.size()) * bit_width + 7) / 8 + 1);

        int bit_offset = 0;
        sequence.push_back(0);

        auto ensure_byte = [&]() {
            if (bit_offset / 8 >= static_cast<int>(sequence.size())) sequence.push_back(0);
            };

        using unsigned_T = typename std::make_unsigned<T>::type;

        for (const auto& x : data) {
            const unsigned_T v = static_cast<unsigned_T>(x); // 两补截断，和你原先逻辑一致
            for (int i = 0; i < bit_width; ++i) {
                ensure_byte();
                const int byte_index = bit_offset / 8;
                const int bit_index_in_byte = bit_offset % 8;
                const int bit_value = static_cast<int>((v >> i) & 0x01);
                if (bit_value) sequence[byte_index] |= static_cast<unsigned char>(1u << bit_index_in_byte);
                ++bit_offset;
            }
        }
        return sequence;
    }

    std::vector<unsigned char> compression(const std::vector<unsigned char>& input, size_t valid_bits);
    double                      compression_ratio(const std::vector<unsigned char>& seq,
        const std::vector<unsigned char>& zipped);

    template<typename T>
    inline void EXTRACT_BIT(T data, int bit_width) {
        // 拆出 data 的低 bit_width 位（两补意义），LSB-first 追加到 _aux
        using unsigned_T = typename std::make_unsigned<T>::type;
        const unsigned_T v = static_cast<unsigned_T>(data);
        for (int i = 0; i < bit_width; ++i) {
            _aux.push_back(static_cast<int>((v >> i) & 0x01));
        }
    }

    template<typename T>
    inline int EXTRACT_LSB(T data) const {
        using unsigned_T = typename std::make_unsigned<T>::type;
        return static_cast<int>(static_cast<unsigned_T>(data) & 0x01u);
    }

    int  get_LSB(int ch, int row, int col);
    void substitute_LSB(int ch, const std::vector<cv::Point>& locs);

    // 预测与直方图
    int prediction_value_MED(int ch, int row, int col);
    double prediction_value_GAP(int ch, int row, int col);
    double prediction_value_RP(int ch, int row, int col);
    double prediction_value_LMV(int ch, int row, int col);
    double  prediction_value_LMMSE(int ch, int row, int col);
    int calculate_prediction_error(int ch, int row, int col);
    void hist_all_function(int ch, int layer);
    std::size_t get_bin_frequency(int value) const;

    // 嵌入（保持原有的三段逻辑 + “β-1 & e==b_opt”跳过规则）
    int embed_data_Abla_all_function(int ch, int layer, int row, int col, int a_opt, int b_opt, int m, int interval, int& s_count, int& i_count, int& e_count);

    // 新增消融实验函数
    std::size_t get_last_embedded_idx(int a, int b) const;
    std::size_t get_last_idx_in_layer(int layer) const;
    double embedding_distortion(int a, int b, std::size_t N) const;

    std::size_t get_shifted(int a, int b) const;

    std::size_t estimate_the_conflict(int ch, int layer, int b, const std::vector<int>& intervals);
    std::size_t derive_inoperable_pixels(int ch, int layer, int b, const std::vector<int>& intervals);
    std::vector<uint8_t> derive_threshold_of_brightness_sequence(int ch, int layer, int brightness_t, int b_opt, int i);


private:
    // 基本数据
    int                         _payload = 0;
    std::vector<int>            _aux;
    std::queue<int>             _bits_master;
    std::queue<int>             _bits;
    std::array<std::queue<int>, 3> _load{};
    std::queue<int>             _load_of_layer_orig;
    cv::Mat                     _orig, _marking, _img;

    struct bin {
        std::size_t freq = 0; // 频率
        std::size_t last_idx = 0; // 线性索引：row*cols + col
    };
    std::unordered_map<int, bin> _hist;
};