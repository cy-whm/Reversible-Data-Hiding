#include "Ablation_experiment_2.1.h"


#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>

//#define LMV 0
#define LMV_weighted 1

//#define RANDOM 0
#define RANDOM_FIXED 1

// 按 LSB-first 把字节流拆成逐位 0/1；只取 valid_bits 个有效位
static std::vector<unsigned char>
unpackBitsLSB(const std::vector<unsigned char>& bytes, size_t valid_bits) {
    std::vector<unsigned char> bits;
    bits.reserve(valid_bits);
    size_t produced = 0;
    for (unsigned char byte : bytes) {
        for (int bitpos = 0; bitpos < 8 && produced < valid_bits; ++bitpos) {
            bits.push_back((byte >> bitpos) & 0x01u);  // LSB first
            ++produced;
        }
        if (produced >= valid_bits) break;
    }
    return bits;
}




// -------------------- 载荷与位置图 --------------------

#ifdef RANDOM
void RDH_wang::generate_random_bits() {
    std::mt19937 gen{ std::random_device{}() };
    std::bernoulli_distribution dist(0.5);

    std::queue<int> empty;
    std::swap(_bits_master, empty);

    for (int i = 0; i < _payload; ++i) {
        _bits_master.push(dist(gen) ? 1 : 0);
    }
    reset_bits();
}
#endif

#ifdef RANDOM_FIXED
void RDH_wang::generate_random_bits() {
    // 固定随机种子，与图1保持一致
    uint32_t seed = 123;
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(0, 1);

    // 清空原有队列
    std::queue<int> empty;
    std::swap(_bits_master, empty);

    // 生成固定序列的随机 bit
    for (int i = 0; i < _payload; ++i) {
        _bits_master.push(dist(gen));  // 0 或 1
    }

    reset_bits();
}
#endif

void RDH_wang::allocate_payload(const std::array<double, 3>& p) {
    CV_Assert(!_bits.empty());
    CV_Assert(_bits.size() == static_cast<std::size_t>(_payload));
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(p[0] >= 0 && p[1] >= 0 && p[2] >= 0);
    const double sum = p[0] + p[1] + p[2];
    CV_Assert(std::abs(sum - 1.0) < 1e-6);

    // 清空上一轮分配
    for (auto& q : _load) { std::queue<int> empty; std::swap(q, empty); }

    const std::size_t total = _bits.size();
    if (!total) return;

    const std::size_t c0 = std::min<std::size_t>(total, static_cast<std::size_t>(std::ceil(p[0] * total)));
    const std::size_t c1 = std::min<std::size_t>(total - c0, static_cast<std::size_t>(std::ceil(p[1] * total)));
    const std::size_t c2 = total - c0 - c1;

    auto take = [&](std::size_t n, int ch) {
        while (n-- && !_bits.empty()) { _load[ch].push(_bits.front()); _bits.pop(); }
        };
    take(c0, 0); take(c1, 1); take(c2, 2);

    const std::size_t total_check = _load[0].size() + _load[1].size() + _load[2].size();
    CV_Assert(total_check == static_cast<std::size_t>(_payload));
}

void RDH_wang::extract_half_capacity(std::queue<int>& out, int ch, int layer) {
    CV_Assert(!_load[ch].empty());
    CV_Assert(layer == 0 || layer == 1);

    if (layer == 0) {
        const std::size_t size = _load[ch].size();
        const std::size_t take = (size + 1) / 2;
        for (std::size_t i = 0; i < take && !_load[ch].empty(); ++i) {
            out.push(_load[ch].front());
            _load[ch].pop();
        }
        _load_of_layer_orig = out;
        return;
    }

    while (!_load[ch].empty()) {
        out.push(_load[ch].front());
        _load[ch].pop();
    }
    _load_of_layer_orig = out;
}

std::vector<int> RDH_wang::location_map_LMV(int channel, int layer)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= channel && channel < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - 2;
    const int real_col = _img.cols - 2;

    std::vector<int> location_map;
    if (real_row < 5 || real_col < 5) return location_map;

    location_map.reserve(((real_row - 4) * (real_col - 4) + 1) / 2);

    for (int y = 2; y < real_row; ++y) {
        for (int x = 2; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            uchar& v = _img.at<cv::Vec3b>(y, x)[channel];
            if (v == 255) { v = 254; location_map.push_back(1); }
            else if (v == 0) { v = 1; location_map.push_back(1); }
            else { location_map.push_back(0); }
        }
    }
    return location_map;
}

// -------------------- 压缩相关 --------------------

std::vector<unsigned char> RDH_wang::compression(const std::vector<unsigned char>& input, size_t valid_bits) {
    if (valid_bits == 0) return {};
    if (valid_bits > input.size() * 8ULL)
        throw std::invalid_argument("compression(): valid_bits exceeds input bit length");

    // 1) 把打包好的字节流按 LSB-first 拆成逐位 0/1
    std::vector<unsigned char> bits = unpackBitsLSB(input, valid_bits);

    // 2) 用字符串流承接字节，再包一层 BitOutputStream
    std::ostringstream oss(std::ios::binary);
    BitOutputStream bout(oss);

    // 3) 32-bit 精度算术编码器（Nayuki）
    ArithmeticEncoder encoder(32, bout);

    // 二元自适应频率表，起始 {1,1} 做平滑
    std::vector<std::uint32_t> init = { 1u, 1u };
    SimpleFrequencyTable freqs(init);

    // 频率总和过大时做缩放，保持 > 0
    auto renorm = [&freqs]() {
        const std::uint32_t TH = (1u << 15);
        if (freqs.getTotal() >= TH) {
            for (int s = 0; s < 2; ++s) {
                std::uint32_t f = freqs.get(s);
                std::uint32_t nf = (f >> 1);
                if (nf == 0) nf = 1;
                freqs.set(s, nf);
            }
        }
        };

    // 4) 逐位写入（符号取 0/1）
    for (unsigned char b : bits) {
        encoder.write(freqs, static_cast<int>(b));
        freqs.increment(static_cast<int>(b));
        renorm();
    }

    // 5) 收尾并取出压缩字节
    encoder.finish();
    bout.finish();

    const std::string payload = oss.str();
    return std::vector<unsigned char>(payload.begin(), payload.end());
}

double RDH_wang::compression_ratio(const std::vector<unsigned char>& seq,
    const std::vector<unsigned char>& zipped) {
    return !seq.empty() ? (1.0 - static_cast<double>(zipped.size()) / seq.size()) * 100.0 : 0.0;
}

// -------------------- 预测/直方图 --------------------

#ifdef LMV
int  RDH_wang::prediction_error_LMV(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(2 <= row && row < _img.rows - 2);
    CV_Assert(2 <= col && col < _img.cols - 2);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int U = _img.at<cv::Vec3b>(row - 1, col)[ch];
    const int L = _img.at<cv::Vec3b>(row, col - 1)[ch];
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];
    const int LU = _img.at<cv::Vec3b>(row - 1, col - 1)[ch];
    const int LD = _img.at<cv::Vec3b>(row + 1, col - 1)[ch];
    const int RU = _img.at<cv::Vec3b>(row - 1, col + 1)[ch];
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    const std::array<std::array<int, 2>, 4> pairs = { {
      {L, R}, {U, D}, {LU, RD}, {LD, RU}
  } };

    // LMV: first = mean, second = var
    std::vector<std::pair<double, double>> mean_var;  mean_var.reserve(4);
    double epsilon = 1e-6;

    for (const auto& pr : pairs)
    {
        const double a = static_cast<double>(pr[0]);
        const double b = static_cast<double>(pr[1]);
        const double m = (a + b) / 2.0;
        const double da = a - m, db = b - m;
        const double v = (da * da + db * db) / 2.0 + epsilon;
        mean_var.emplace_back(std::pair(m, v));
    }

    // 找到方差(second)最小的那一对
    auto it = std::min_element(
        mean_var.begin(), mean_var.end(),
        [](const auto& a, const auto& b) {
            return a.second < b.second;     // 按 var 比较
        }
    );
    const double m_best = it->first;

    // 预测值：四舍五入并裁剪
    int pred = static_cast<int>(std::lround(m_best));
    if (pred < 0) pred = 0; else if (pred > 255) pred = 255;

    return cur - pred;
}
#endif

#ifdef LMV_weighted
int  RDH_wang::prediction_error_LMV(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(2 <= row && row < _img.rows - 2);
    CV_Assert(2 <= col && col < _img.cols - 2);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int U = _img.at<cv::Vec3b>(row - 1, col)[ch];
    const int L = _img.at<cv::Vec3b>(row, col - 1)[ch];
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];
    const int LU = _img.at<cv::Vec3b>(row - 1, col - 1)[ch];
    const int LD = _img.at<cv::Vec3b>(row + 1, col - 1)[ch];
    const int RU = _img.at<cv::Vec3b>(row - 1, col + 1)[ch];
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    const std::array<std::array<int, 2>, 4> pairs = { { {L, R}, {U, D}, {LU, RD}, {LD, RU} } };

    // LMV: first = mean, second = var
    std::vector<std::pair<double, double>> mean_var;  mean_var.reserve(4);
    double epsilon = 1e-6;

    for (const auto& pr : pairs)
    {
        const double a = static_cast<double>(pr[0]);
        const double b = static_cast<double>(pr[1]);
        const double m = (a + b) / 2.0;
        const double da = a - m, db = b - m;
        const double v = (da * da + db * db) / 2.0 + epsilon;
        mean_var.emplace_back(std::pair(m, v));
    }

    double sum_weight = 0.0;
    for (const auto& x : mean_var)
    {
        sum_weight += 1.0 / x.second;
    }
    double m_best = 0.0;
    for (const auto& x : mean_var)
    {
        m_best += ((1.0 / x.second) / sum_weight) * x.first;
    }

    // 预测值：四舍五入并裁剪
    int pred = static_cast<int>(std::lround(m_best));
    if (pred < 0) pred = 0; else if (pred > 255) pred = 255;

    return cur - pred;
}
#endif

void RDH_wang::hist_LMV(int ch, int layer)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    _hist.clear();

    const int real_row = _img.rows - 2;
    const int real_col = _img.cols - 2;
    if (real_row < 5 || real_col < 5) return;

    std::size_t seq = 1;
    for (int y = 2; y < real_row; ++y) {
        for (int x = 2; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            const int e = prediction_error_LMV(ch, y, x);
            const auto id = seq++;

            auto& b = _hist[e];
            ++b.freq;
            b.last_idx = id;
        }
    }
}

std::size_t RDH_wang::get_bin_frequency(int key) const {
    const auto it = _hist.find(key);
    if (it == _hist.end()) return 0;
    return it->second.freq;
}

// -------------------- 嵌入与 LSB 替换 --------------------

int RDH_wang::embed_data_Abla_LMV(int ch, int layer, int row, int col, int a_opt, int b_opt, int m)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(row >= 2 && row < _img.rows - 2 && col >= 2 && col < _img.cols - 2);
    CV_Assert(m == 0 || m == 1);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int e = prediction_error_LMV(ch, row, col);

    // 1) 外侧移位
    if (e < a_opt || e > b_opt) {
        const int new_val = cur + (e < 0 ? -1 : +1);
        CV_Assert(0 <= new_val && new_val <= 255);
        _img.at<cv::Vec3b>(row, col)[ch] = static_cast<uchar>(new_val);
        return 1;
    }

    // 2) 扩展仓嵌入
    if (e == a_opt || e == b_opt) {
        const int new_val = cur + ((e < 0) ? -m : +m);
        CV_Assert(0 <= new_val && new_val <= 255);
        _img.at<cv::Vec3b>(row, col)[ch] = static_cast<uchar>(new_val);
        return 0;
    }

    // 3) 中间不变
    return 1;
}

int RDH_wang::get_LSB(int ch, int row, int col) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(row >= 0 && row < _img.rows && col >= 0 && col < _img.cols);

    const uchar v = _img.at<cv::Vec3b>(row, col)[ch];
    return EXTRACT_LSB(v);
}

void RDH_wang::substitute_LSB(int ch, const std::vector<cv::Point>& locs) {
    CV_Assert(_img.depth() == CV_8U);
    CV_Assert(ch >= 0 && ch < _img.channels());
    CV_Assert(locs.size() == _aux.size());

    for (std::size_t j = 0; j < locs.size(); ++j) {
        const auto& pt = locs[j];
        CV_Assert(0 <= pt.x && pt.x < _img.cols && 0 <= pt.y && pt.y < _img.rows);

        const uchar b = static_cast<uchar>(_aux[j] & 1u);
        cv::Vec3b& pix = _img.at<cv::Vec3b>(pt.y, pt.x);
        pix[ch] = static_cast<uchar>((pix[ch] & static_cast<uchar>(~1u)) | b);
    }
}