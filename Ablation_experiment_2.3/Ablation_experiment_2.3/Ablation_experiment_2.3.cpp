#include "Ablation_experiment_2.3.h"


#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>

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

void RDH_wang::get_load(std::queue<int>& out, int ch)
{
    CV_Assert(!_load[ch].empty());

    while (!_load[ch].empty()) {
        out.push(_load[ch].front());
        _load[ch].pop();
    }
}

std::vector<int> RDH_wang::location_map_GAP(int channel)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= channel && channel < _img.channels());

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;

    std::vector<int> location_map;
    if (real_row < 7 || real_col < 7) return location_map;

    location_map.reserve(((real_row - 4) * (real_col - 4) + 1) / 2);

    for (int y = SAFE_ROW; y < real_row; ++y) {
        for (int x = SAFE_COL; x < real_col; ++x) {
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

int RDH_wang::prediction_error_GAP(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(SAFE_ROW <= row && row < _img.rows - SAFE_ROW);
    CV_Assert(SAFE_COL <= col && col < _img.cols - SAFE_COL);

    // 当前像素 y
    const int cur = _img.at<cv::Vec3b>(row, col)[ch];

    // 7 个参考像素（对应 v1, v2, v3, v4, v5, v7, v8）
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch]; // v1
    const int RR = _img.at<cv::Vec3b>(row, col + 2)[ch]; // v2
    const int LD = _img.at<cv::Vec3b>(row + 1, col - 1)[ch]; // v3
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch]; // v4
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch]; // v5
    const int LDD = _img.at<cv::Vec3b>(row + 2, col - 1)[ch]; // v7
    const int DD = _img.at<cv::Vec3b>(row + 2, col)[ch]; // v8

    // 垂直 / 水平梯度（dv, dh）
    const int dv = std::abs(R - RD) +
        std::abs(LD - LDD) +
        std::abs(D - DD);

    const int dh = std::abs(R - RR) +
        std::abs(LD - D) +
        std::abs(D - RD);

    const int delta = dv - dh;

    // 线性模型 u
    const double u = 0.5 * (static_cast<double>(R) + static_cast<double>(D)) +
        0.25 * (static_cast<double>(LD) - static_cast<double>(RD));

    double z; // 预测值（可能是小数）

    if (delta > 80) {
        z = static_cast<double>(R);
    }
    else if (delta > 32) {
        // (v1 + u) / 2
        z = (static_cast<double>(R) + u) * 0.5;
    }
    else if (delta > 8) {
        // (v1 + 3u) / 4
        z = (static_cast<double>(R) + 3.0 * u) * 0.25;
    }
    else if (delta >= -8) {
        // 中性区域，直接用 u
        z = u;
    }
    else if (delta >= -32) {
        // (v4 + 3u) / 4
        z = (static_cast<double>(D) + 3.0 * u) * 0.25;
    }
    else if (delta >= -80) {
        // (v4 + u) / 2
        z = (static_cast<double>(D) + u) * 0.5;
    }
    else {
        z = static_cast<double>(D);
    }

    // 四舍五入并裁剪到 [0, 255]
    int pred = static_cast<int>(std::lround(z));
    if (pred < 0)      pred = 0;
    else if (pred > 255) pred = 255;

    return cur - pred;
}

void RDH_wang::hist_GAP(int ch)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());

    _hist.clear();

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;
    if (real_row < 5 || real_col < 5) return;

    std::size_t seq = 1;
    for (int y = SAFE_ROW; y < real_row; ++y) {
        for (int x = SAFE_COL; x < real_col; ++x) {
            const int e = prediction_error_GAP(ch, y, x);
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

bool RDH_wang::embed_data_Abla_GAP(int row, int col, int m, int ch, int a_opt, int b_opt)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(row >= SAFE_ROW && row < _img.rows - SAFE_ROW && col >= SAFE_COL && col < _img.cols - SAFE_COL);
    CV_Assert(m == 0 || m == 1);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int e = prediction_error_GAP(ch, row, col);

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