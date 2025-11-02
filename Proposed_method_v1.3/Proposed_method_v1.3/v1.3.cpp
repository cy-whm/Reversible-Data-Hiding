#include "v1.3.h"


#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>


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

std::vector<int> RDH_wang::derive_location_map(int channel, int layer, int& count) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= channel && channel < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - 1;
    const int real_col = _img.cols - 1;

    std::vector<int> location_map;
    if (real_row < 2 || real_col < 2) return location_map;

    location_map.reserve(((real_row - 2) * (real_col - 2) + 1) / 2);

    for (int y = 1; y < real_row; ++y) {
        for (int x = 1; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            uchar& v = _img.at<cv::Vec3b>(y, x)[channel];
            if (v == 255) { v = 254; location_map.push_back(1); count++; }
            else if (v == 0) { v = 1; location_map.push_back(1); count++; }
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

int RDH_wang::calculate_prediction_error(int ch, int row, int col, const std::vector<int>& coes) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(1 <= row && row < _img.rows - 1);
    CV_Assert(1 <= col && col < _img.cols - 1);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int U = _img.at<cv::Vec3b>(row - 1, col)[ch];
    const int L = _img.at<cv::Vec3b>(row, col - 1)[ch];
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    std::array<int, 2> preds{};
    // MED（按你现有定义）
    int med = 0;
    if (RD >= std::max(D, R))       med = std::min(D, R);
    else if (RD <= std::min(D, R))  med = std::max(D, R);
    else                            med = D + R - RD;
    preds[0] = med;

    // Rhombus
    preds[1] = (U + L + D + R) / 4;

    int predicted_value = 0;
    // 只用到前两个系数（和你原代码一致）
    if (!coes.empty()) {
        const int c0 = coes[0];
        const int c1 = (coes.size() > 1 ? coes[1] : 0);
        predicted_value = c0 * preds[0] + c1 * preds[1];
    }
    return cur - predicted_value;
}

void RDH_wang::derive_histogram(int ch, int layer, const std::vector<int>& coes) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    _hist.clear();

    const int real_row = _img.rows - 1;
    const int real_col = _img.cols - 1;
    if (real_row < 3 || real_col < 3) return;

    std::size_t seq = 1;
    for (int y = 1; y < real_row; ++y) {
        for (int x = 1; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            const int e = calculate_prediction_error(ch, y, x, coes);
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

std::size_t RDH_wang::embedding_capacity(int a, int b) const {
    if (a == b) return get_bin_frequency(a);
    return get_bin_frequency(a) + get_bin_frequency(b);
}

std::size_t RDH_wang::get_last_embedded_idx(int a, int b) const {
    auto get_last = [this](int k) -> std::size_t {
        const auto it = _hist.find(k);
        return (it != _hist.end()) ? it->second.last_idx : 0u;
        };
    return (a == b) ? get_last(a) : std::max(get_last(a), get_last(b));
}

std::size_t RDH_wang::get_last_idx_in_layer(int layer) const {
    CV_Assert(layer == 0 || layer == 1);
    const std::size_t inner_rows = static_cast<std::size_t>(_img.rows - 2);
    const std::size_t inner_cols = static_cast<std::size_t>(_img.cols - 2);
    if (!inner_rows || !inner_cols) return 0;

    const std::size_t N = inner_rows * inner_cols;
    return N / 2 + static_cast<std::size_t>((N & 1u) && (layer == 0));
}

double RDH_wang::embedding_distortion(int a, int b, std::size_t N) const {
    if (N == 0) return 0.0;
    if (a > b) std::swap(a, b);

    std::size_t unchanged = 0;
    for (int i = a + 1; i < b; ++i) unchanged += get_bin_frequency(i);
    return 1.0 - static_cast<double>(unchanged) / static_cast<double>(N);
}

// -------------------- 嵌入与 LSB 替换 --------------------

int RDH_wang::embed_data(int row, int col, int m, int ch,
    int a_opt, int b_opt, const std::vector<int>& coes,
    int interval, int /*layer*/) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(row >= 1 && row < _img.rows - 1 && col >= 1 && col < _img.cols - 1);
    CV_Assert(m == 0 || m == 1);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int e = calculate_prediction_error(ch, row, col, coes);
    const int brightness = cur;

    // 超阈值：不参与
    if (brightness >= interval) return 1;

    // 保证可逆：β-1 且 e==b_opt 的“边界不确定像素”直接跳过
    if (brightness == interval - 1 && e == b_opt) return 1;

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

// -------------------- 阈值图与简化冲突估计 --------------------

std::vector<uint8_t> RDH_wang::derive_brightness_t_map(int ch, int layer, int brightness_t,
    int b_opt, const std::vector<int>& coes) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - 1;
    const int real_col = _img.cols - 1;

    std::vector<uint8_t> map_bits;
    if (real_row < 2 || real_col < 2) return map_bits;

    map_bits.reserve(static_cast<std::size_t>((real_row - 2) * (real_col - 2)) / 2);

    const uchar beta = static_cast<uchar>(brightness_t);

    for (int y = 1; y < real_row; ++y) {
        for (int x = 1; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            const int  e = calculate_prediction_error(ch, y, x, coes);
            const uchar v = _img.at<cv::Vec3b>(y, x)[ch];

            if (v == beta && e > b_opt)                 map_bits.push_back(1);
            else if (v == static_cast<uchar>(beta - 1) && e > b_opt) map_bits.push_back(0);
        }
    }
    return map_bits;
}

// 简化版：对给定 b，遍历全部阈值β_i，统计 (v==β_i 或 v==β_i-1) 且 e>b 的条目数，取最大值
std::size_t RDH_wang::estimate_the_conflict(int ch, int layer, int b,
    const std::vector<int>& intervals,
    const std::vector<int>& coes) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - 1;
    const int real_col = _img.cols - 1;

    std::size_t max_count = 0;
    if (real_row < 2 || real_col < 2) return max_count;

    //// 建一个 256 的查表，O(1) 判断“是否某个 β 或 β-1”
    //std::array<uint8_t, 256> tag{}; tag.fill(0);
    //for (int beta : intervals) {
    //    if (0 <= beta && beta <= 255) tag[static_cast<uint8_t>(beta)] = 1;
    //    if (1 <= beta && beta - 1 <= 255) tag[static_cast<uint8_t>(beta - 1)] = 1;
    //}

    for (int beta : intervals) {
        if (beta < 0 || beta > 255) continue;
        const uchar b0 = static_cast<uchar>(beta);
        const uchar b1 = static_cast<uchar>(beta - 1);

        std::size_t count = 0;
        for (int y = 1; y < real_row; ++y) {
            for (int x = 1; x < real_col; ++x) {
                if (((y + x) & 1) != layer) continue;

                const cv::Vec3b& px = _img.at<cv::Vec3b>(y, x);
                const uchar v = px[ch];
                if (v != b0 && v != b1) continue;

                const int e = calculate_prediction_error(ch, y, x, coes);
                if (e > b) ++count;
            }
        }
        if (count > max_count) max_count = count;
    }
    return max_count;
}

std::size_t RDH_wang::derive_inoperable_pixels(int ch, int layer, int b,
    const std::vector<int>& intervals,
    const std::vector<int>& coes)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - 1;
    const int real_col = _img.cols - 1;

    std::size_t max_count = 0;
    if (real_row < 2 || real_col < 2) return max_count;

    for (int beta : intervals) {
        if (beta < 0 || beta > 255) continue;

        std::size_t count = 0;
        for (int y = 1; y < real_row; ++y) {
            for (int x = 1; x < real_col; ++x) {
                if (((y + x) & 1) != layer) continue;

                const cv::Vec3b& pixel = _img.at<cv::Vec3b>(y, x);
                const uchar val = pixel[ch];
                if (val != beta - 1) continue;

                const int e = calculate_prediction_error(ch, y, x, coes);
                if (e == b) ++count;
            }
        }
        if (count > max_count) max_count = count;
    }
    return max_count;
}