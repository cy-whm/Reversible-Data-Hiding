#include "Ablation_experiment_5.h"


#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>

//#define LMMSE 0
#define LMMSE_ADAPTIVE 1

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

std::vector<int> RDH_wang::location_map_all_function(int channel, int layer)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= channel && channel < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;

    std::vector<int> location_map;
    if (real_row < 7 || real_col < 7) return location_map;

    location_map.reserve(((real_row - 4) * (real_col - 4) + 1) / 2);

    for (int y = SAFE_ROW; y < real_row; ++y) {
        for (int x = SAFE_COL; x < real_col; ++x) {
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

int  RDH_wang::prediction_value_MED(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(2 <= row && row < _img.rows - 2);
    CV_Assert(2 <= col && col < _img.cols - 2);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    // MED（按现有定义）
    int med = 0;
    if (RD >= std::max(D, R))       med = std::min(D, R);
    else if (RD <= std::min(D, R))  med = std::max(D, R);
    else                            med = D + R - RD;

    return med;
}

double RDH_wang::prediction_value_GAP(int ch, int row, int col)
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

    double pred = z;

    //// 四舍五入并裁剪到 [0, 255]
    //int pred = static_cast<int>(std::lround(z));
    //if (pred < 0)      pred = 0;
    //else if (pred > 255) pred = 255;

    return pred;
}

double  RDH_wang::prediction_value_RP(int ch, int row, int col)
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

    //// Rhombus
    //int rp = (U + L + D + R) / 4;

    double pred = static_cast<double>(U + L + D + R) / 4.0;

    return pred;
}

double  RDH_wang::prediction_value_LMV(int ch, int row, int col)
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

    //// 预测值：四舍五入并裁剪
    //int pred = static_cast<int>(std::lround(m_best));
    //if (pred < 0) pred = 0; else if (pred > 255) pred = 255;

    return m_best;
}

#ifdef LMMSE
double RDH_wang::prediction_value_LMMSE(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(SAFE_ROW <= row && row < _img.rows - SAFE_ROW);
    CV_Assert(SAFE_COL <= col && col < _img.cols - SAFE_COL);

    // 当前像素
    const int cur = _img.at<cv::Vec3b>(row, col)[ch];

    // 四邻 + 6 个扩展邻域（用于 LD / RD 样本）
    const int U = _img.at<cv::Vec3b>(row - 1, col)[ch];
    const int L = _img.at<cv::Vec3b>(row, col - 1)[ch];
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];

    const int LU = _img.at<cv::Vec3b>(row - 1, col - 1)[ch];
    const int LD = _img.at<cv::Vec3b>(row + 1, col - 1)[ch];
    const int RU = _img.at<cv::Vec3b>(row - 1, col + 1)[ch];
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    const int LUU = _img.at<cv::Vec3b>(row - 2, col - 1)[ch];
    const int LUL = _img.at<cv::Vec3b>(row - 1, col - 2)[ch];
    const int LDL = _img.at<cv::Vec3b>(row + 1, col - 2)[ch];
    const int LDD = _img.at<cv::Vec3b>(row + 2, col - 1)[ch];

    const int RUU = _img.at<cv::Vec3b>(row - 2, col + 1)[ch];
    const int RUR = _img.at<cv::Vec3b>(row - 1, col + 2)[ch];
    const int RDR = _img.at<cv::Vec3b>(row + 1, col + 2)[ch];
    const int RDD = _img.at<cv::Vec3b>(row + 2, col + 1)[ch];

    // =======================
    //   构造 10 个样本 Z, y
    //   前 8 行来自局部块扫描，每个样本 [U D L R 1]
    // =======================
    Eigen::Matrix<double, 20, 5> Z; // 10 样本 × (4 特征 + 1)
    Eigen::Matrix<double, 20, 1> y;

    int r = 0;
    for (int i = row - 2; i <= row + 2; ++i)
    {
        // 第一行只从 col 开始，保证不取到 (row, col) 左边已经嵌入过的像素
        //int j_loc = (i > row) ? (col - 2) : col;

        for (int j = col - 2; j <= col + 2; ++j)
        {
            // 跳过 3×3 邻域内的所有像素（Chebyshev 距离 ≤ 1）
            if (abs(i - row) <= 1 && abs(j - col) <= 1)
                continue;

            if (r >= 16)
                break;  // 前 8 行用扫描样本，8 之后留给 LD / RD

            double U_cur = static_cast<double>(_img.at<cv::Vec3b>(i - 1, j)[ch]);
            double D_cur = static_cast<double>(_img.at<cv::Vec3b>(i + 1, j)[ch]);
            double L_cur = static_cast<double>(_img.at<cv::Vec3b>(i, j - 1)[ch]);
            double R_cur = static_cast<double>(_img.at<cv::Vec3b>(i, j + 1)[ch]);

            Z(r, 0) = U_cur;
            Z(r, 1) = D_cur;
            Z(r, 2) = L_cur;
            Z(r, 3) = R_cur;
            Z(r, 4) = 1.0;

            y(r, 0) = static_cast<double>(_img.at<cv::Vec3b>(i, j)[ch]);

            ++r;
        }
        if (r >= 16)
            break;
    }

    CV_Assert(r == 16);  // 安全检查：确保真的填满了 0~7 行

    // 样本 16：中心在 LU (NW)
    // N = LUU, S = L,   W = LUL, E = U
    Z(16, 0) = static_cast<double>(LUU);
    Z(16, 1) = static_cast<double>(L);
    Z(16, 2) = static_cast<double>(LUL);
    Z(16, 3) = static_cast<double>(U);
    Z(16, 4) = 1.0;
    y(16, 0) = static_cast<double>(LU);

    // 样本 17：中心在 RU (NE)
    // N = RUU, S = R,   W = U,    E = RUR
    Z(17, 0) = static_cast<double>(RUU);
    Z(17, 1) = static_cast<double>(R);
    Z(17, 2) = static_cast<double>(U);
    Z(17, 3) = static_cast<double>(RUR);
    Z(17, 4) = 1.0;
    y(17, 0) = static_cast<double>(RU);

    // =============================
    // 样本 18 (索引 18): LD (左下)
    // =============================
    Z(18, 0) = static_cast<double>(L);     // N
    Z(18, 1) = static_cast<double>(LDD);   // S
    Z(18, 2) = static_cast<double>(LDL);   // W
    Z(18, 3) = static_cast<double>(D);     // E
    Z(18, 4) = 1.0;
    y(18, 0) = static_cast<double>(LD);

    // =============================
    // 样本 19 (索引 19): RD (右下)
    // =============================
    Z(19, 0) = static_cast<double>(R);     // N
    Z(19, 1) = static_cast<double>(RDD);   // S
    Z(19, 2) = static_cast<double>(D);     // W
    Z(19, 3) = static_cast<double>(RDR);   // E
    Z(19, 4) = 1.0;
    y(19, 0) = static_cast<double>(RD);

    // ================================================
    //   岭回归： (Z? Z + λI) w = Z? y
    // ================================================
    const double lambda = 1.0;
    constexpr int F = 4;          // 特征数
    constexpr int DIM = F + 1;      // 特征 + 偏置 = 5

    Eigen::Matrix<double, DIM, DIM> A = Z.transpose() * Z;

    // 正则化：只惩罚前 4 个权重，不惩罚偏置
    for (int j = 0; j < F; ++j)
        A(j, j) += lambda;

    Eigen::Matrix<double, DIM, 1> rhs = Z.transpose() * y;

    // 权重： w = [w_U, w_D, w_L, w_R, b]
    Eigen::Matrix<double, DIM, 1> wb = A.ldlt().solve(rhs);

    // ===========================
    // 用当前像素的 (U,D,L,R) 预测
    // ===========================
    Eigen::Matrix<double, DIM, 1> z_cur;
    z_cur << static_cast<double>(U),
        static_cast<double>(D),
        static_cast<double>(L),
        static_cast<double>(R),
        1.0;

    double pred = wb.dot(z_cur);

    /*int pred = static_cast<int>(std::lround(x_hat));
    if (pred < 0) pred = 0;
    else if (pred > 255) pred = 255;*/

    return pred;
}
#endif

#ifdef LMMSE_ADAPTIVE
double RDH_wang::prediction_value_LMMSE(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(SAFE_ROW <= row && row < _img.rows - SAFE_ROW);
    CV_Assert(SAFE_COL <= col && col < _img.cols - SAFE_COL);

    // 当前像素
    const int cur = _img.at<cv::Vec3b>(row, col)[ch];

    // 四邻 + 6 个扩展邻域（用于 LD / RD 样本）
    const int U = _img.at<cv::Vec3b>(row - 1, col)[ch];
    const int L = _img.at<cv::Vec3b>(row, col - 1)[ch];
    const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
    const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];

    const int LU = _img.at<cv::Vec3b>(row - 1, col - 1)[ch];
    const int LD = _img.at<cv::Vec3b>(row + 1, col - 1)[ch];
    const int RU = _img.at<cv::Vec3b>(row - 1, col + 1)[ch];
    const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

    const int LUU = _img.at<cv::Vec3b>(row - 2, col - 1)[ch];
    const int LUL = _img.at<cv::Vec3b>(row - 1, col - 2)[ch];
    const int LDL = _img.at<cv::Vec3b>(row + 1, col - 2)[ch];
    const int LDD = _img.at<cv::Vec3b>(row + 2, col - 1)[ch];

    const int RUU = _img.at<cv::Vec3b>(row - 2, col + 1)[ch];
    const int RUR = _img.at<cv::Vec3b>(row - 1, col + 2)[ch];
    const int RDR = _img.at<cv::Vec3b>(row + 1, col + 2)[ch];
    const int RDD = _img.at<cv::Vec3b>(row + 2, col + 1)[ch];

    // =======================
    //   构造 20 个样本 Z, y
    // =======================
    Eigen::Matrix<double, 20, 5> Z; // 一行: [U D L R 1]
    Eigen::Matrix<double, 20, 1> y;

    int r = 0;
    for (int i = row - 2; i <= row + 2; ++i)
    {
        for (int j = col - 2; j <= col + 2; ++j)
        {
            // 跳过 3×3 邻域 (Chebyshev 距离 <= 1)
            if (std::abs(i - row) <= 1 && std::abs(j - col) <= 1)
                continue;

            if (r >= 16)
                break;  // 只取 16 个环形样本

            double U_cur = static_cast<double>(_img.at<cv::Vec3b>(i - 1, j)[ch]);
            double D_cur = static_cast<double>(_img.at<cv::Vec3b>(i + 1, j)[ch]);
            double L_cur = static_cast<double>(_img.at<cv::Vec3b>(i, j - 1)[ch]);
            double R_cur = static_cast<double>(_img.at<cv::Vec3b>(i, j + 1)[ch]);

            Z(r, 0) = U_cur;
            Z(r, 1) = D_cur;
            Z(r, 2) = L_cur;
            Z(r, 3) = R_cur;
            Z(r, 4) = 1.0;

            y(r, 0) = static_cast<double>(_img.at<cv::Vec3b>(i, j)[ch]);

            ++r;
        }
        if (r >= 16)
            break;
    }

    CV_Assert(r == 16);  // 环形样本应当正好 16 个

    // 样本 16：LU
    Z(16, 0) = static_cast<double>(LUU);
    Z(16, 1) = static_cast<double>(L);
    Z(16, 2) = static_cast<double>(LUL);
    Z(16, 3) = static_cast<double>(U);
    Z(16, 4) = 1.0;
    y(16, 0) = static_cast<double>(LU);

    // 样本 17：RU
    Z(17, 0) = static_cast<double>(RUU);
    Z(17, 1) = static_cast<double>(R);
    Z(17, 2) = static_cast<double>(U);
    Z(17, 3) = static_cast<double>(RUR);
    Z(17, 4) = 1.0;
    y(17, 0) = static_cast<double>(RU);

    // 样本 18：LD
    Z(18, 0) = static_cast<double>(L);     // N
    Z(18, 1) = static_cast<double>(LDD);   // S
    Z(18, 2) = static_cast<double>(LDL);   // W
    Z(18, 3) = static_cast<double>(D);     // E
    Z(18, 4) = 1.0;
    y(18, 0) = static_cast<double>(LD);

    // 样本 19：RD
    Z(19, 0) = static_cast<double>(R);     // N
    Z(19, 1) = static_cast<double>(RDD);   // S
    Z(19, 2) = static_cast<double>(D);     // W
    Z(19, 3) = static_cast<double>(RDR);   // E
    Z(19, 4) = 1.0;
    y(19, 0) = static_cast<double>(RD);

    // ================================================
    //   岭回归： (Z^T Z + Λ) w = Z^T y
    //   Λ = diag(λ, λ, λ, λ, 0)，偏置项不惩罚
    // ================================================
    constexpr int F = 4;          // 被惩罚的特征数 (U,D,L,R)
    constexpr int DIM = F + 1;      // 特征 + 偏置 = 5

    Eigen::Matrix<double, DIM, DIM> A = Z.transpose() * Z;

    // ---- 自适应 λ：注意 255^2 的归一化因子 ----
    constexpr double beta = 0.05;              // 建议 0.05 ~ 0.3
    constexpr double range2 = 255.0 * 255.0;    // 8-bit 动态范围平方

    double trace_ZTZ = 0.0;
    for (int j = 0; j < F; ++j)
        trace_ZTZ += A(j, j);                   // 只看前 4 个特征

    double lambda = beta * (trace_ZTZ / (static_cast<double>(F) * range2));
    // 防止极端平坦区域出现 λ≈0 的数值问题
    if (lambda < 1e-6)
        lambda = 1e-6;

    // 正则化：只惩罚前 4 个权重，不惩罚偏置
    for (int j = 0; j < F; ++j)
        A(j, j) += lambda;

    Eigen::Matrix<double, DIM, 1> rhs = Z.transpose() * y;

    // 权重： w = [w_U, w_D, w_L, w_R, b]
    Eigen::Matrix<double, DIM, 1> wb = A.ldlt().solve(rhs);

    // ===========================
    // 用当前像素的 (U,D,L,R) 预测
    // ===========================
    Eigen::Matrix<double, DIM, 1> z_cur;
    z_cur << static_cast<double>(U),
        static_cast<double>(D),
        static_cast<double>(L),
        static_cast<double>(R),
        1.0;

    double pred = wb.dot(z_cur);

    /*int pred = static_cast<int>(std::lround(x_hat));
    if (pred < 0)      pred = 0;
    else if (pred > 255) pred = 255;*/

    return pred;
}
#endif

int RDH_wang::calculate_prediction_error(int ch, int row, int col)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(SAFE_ROW <= row && row < _img.rows - SAFE_ROW);
    CV_Assert(SAFE_COL <= col && col < _img.cols - SAFE_COL);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    std::array<double, 5> coes;
    coes[0] = 0.05;
    coes[1] = 0.05;
    coes[2] = 0.2;
    coes[3] = 0.2;
    coes[4] = 0.5;

    std::array<double, 5> prediction_value;
    prediction_value[0] = prediction_value_MED(ch, row, col);
    prediction_value[1] = prediction_value_GAP(ch, row, col);
    prediction_value[2] = prediction_value_RP(ch, row, col);
    prediction_value[3] = prediction_value_LMV(ch, row, col);
    prediction_value[4] = prediction_value_LMMSE(ch, row, col);

    double pre = 0;  // 留点余量，以后想多加几个预测器也安全
    for (int i = 0; i < prediction_value.size(); ++i) {
        pre += coes[i] * static_cast<double>(prediction_value[i]);
    }

    //double pre = prediction_value_LMMSE(ch, row, col);
    //double pre = prediction_value_RP(ch, row, col);

    int pred = static_cast<int>(std::lround(pre));

    if (pred < 0)      pred = 0;
    else if (pred > 255) pred = 255;

    return cur - pred;
}

void RDH_wang::hist_all_function(int ch, int layer)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    _hist.clear();

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;
    if (real_row < 7 || real_col < 7) return;

    std::size_t seq = 1;
    for (int y = SAFE_ROW; y < real_row; ++y) {
        for (int x = SAFE_COL; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            const int e = calculate_prediction_error(ch, y, x);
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

std::size_t RDH_wang::get_last_embedded_idx(int a, int b) const {
    auto get_last = [this](int k) -> std::size_t {
        const auto it = _hist.find(k);
        return (it != _hist.end()) ? it->second.last_idx : 0u;
        };
    return (a == b) ? get_last(a) : std::max(get_last(a), get_last(b));
}

std::size_t RDH_wang::get_last_idx_in_layer(int layer) const {
    CV_Assert(layer == 0 || layer == 1);
    const std::size_t inner_rows = static_cast<std::size_t>(_img.rows - SAFE_ROW);
    const std::size_t inner_cols = static_cast<std::size_t>(_img.cols - SAFE_COL);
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

std::size_t RDH_wang::get_shifted(int a, int b) const
{
    if (a > b) std::swap(a, b);

    std::size_t unchanged = 0;
    for (int i = a + 1; i < b; ++i) unchanged += get_bin_frequency(i);
    unchanged += get_bin_frequency(a) + get_bin_frequency(b);

    std::size_t all = 0;
    for (const auto& x : _hist)
    {
        all += x.second.freq;
    }

    std::size_t shifted = all - unchanged;

    return shifted;
}

// -------------------- 嵌入与 LSB 替换 --------------------

int RDH_wang::embed_data_Abla_all_function(int ch, int layer, int row, int col, int a_opt, int b_opt, int m, int interval, int& s_count, int& i_count, int& e_count)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(row >= SAFE_ROW && row < _img.rows - SAFE_ROW && col >= SAFE_COL && col < _img.cols - SAFE_COL);
    CV_Assert(m == 0 || m == 1);

    const int cur = _img.at<cv::Vec3b>(row, col)[ch];
    const int e = calculate_prediction_error(ch, row, col);
    const int brightness = cur;

    // 超阈值：不参与
    if (brightness >= interval) return 1;

    // 保证可逆：β-1 且 e==b_opt 的“边界不确定像素”直接跳过
    if (interval < 255) { // 亮度阈值为255时，已有位置图提前处理像素，不用再依赖标签序列等保证可逆性。
        if (brightness == interval - 1 && e == b_opt) return 1;
    }

    // 1) 外侧移位
    if (e < a_opt || e > b_opt) {
        const int new_val = cur + (e < 0 ? -1 : +1);
        CV_Assert(0 <= new_val && new_val <= 255);
        _img.at<cv::Vec3b>(row, col)[ch] = static_cast<uchar>(new_val);
        ++s_count;
        return 1;
    }

    // 2) 扩展仓嵌入
    if (e == a_opt || e == b_opt) {
        const int new_val = cur + ((e < 0) ? -m : +m);
        CV_Assert(0 <= new_val && new_val <= 255);
        _img.at<cv::Vec3b>(row, col)[ch] = static_cast<uchar>(new_val);
        ++e_count;
        return 0;
    }

    // 3) 中间不变
    ++i_count;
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
    //std::cout << "locs.size():" << locs.size() << " " << "_aux.size():" << _aux.size() << std::endl;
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

std::vector<uint8_t> RDH_wang::derive_threshold_of_brightness_sequence(int ch, int layer, int brightness_t, int b_opt, int i) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;

    std::vector<uint8_t> map_bits;
    if (real_row < 7 || real_col < 7) return map_bits;

    if (i == 4) return map_bits;

    const uchar beta = static_cast<uchar>(brightness_t);

    for (int y = SAFE_ROW; y < real_row; ++y) {
        for (int x = SAFE_COL; x < real_col; ++x) {
            if (((y + x) & 1) != layer) continue;

            const int  e = calculate_prediction_error(ch, y, x);
            const uchar v = _img.at<cv::Vec3b>(y, x)[ch];

            if (v == beta && e > b_opt + 1)                 map_bits.push_back(1);
            else if (v == static_cast<uchar>(beta - 1) && e > b_opt + 1) map_bits.push_back(0);
        }
    }
    return map_bits;
}

// 简化版：对给定 b，遍历全部阈值β_i，统计 (v==β_i 或 v==β_i-1) 且 e>b 的条目数，取最大值
std::size_t RDH_wang::estimate_the_conflict(int ch, int layer, int b, const std::vector<int>& intervals) {
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;

    std::size_t max_count = 0;
    if (real_row < 7 || real_col < 7) return max_count;

    for (int beta : intervals) {
        if (beta < 0 || beta > 255) continue;
        const uchar b0 = static_cast<uchar>(beta);
        const uchar b1 = static_cast<uchar>(beta - 1);

        std::size_t count = 0;
        if (beta < 255) {
            for (int y = SAFE_ROW; y < real_row; ++y) {
                for (int x = SAFE_COL; x < real_col; ++x) {
                    if (((y + x) & 1) != layer) continue;

                    const cv::Vec3b& px = _img.at<cv::Vec3b>(y, x);
                    const uchar v = px[ch];
                    if (v != b0 && v != b1) continue;

                    const int e = calculate_prediction_error(ch, y, x);
                    if (e > b + 1) ++count;
                }
            }
        }
        if (count > max_count) max_count = count;
    }
    return max_count;
}

std::size_t RDH_wang::derive_inoperable_pixels(int ch, int layer, int b, const std::vector<int>& intervals)
{
    CV_Assert(_img.type() == CV_8UC3);
    CV_Assert(0 <= ch && ch < _img.channels());
    CV_Assert(layer == 0 || layer == 1);

    const int real_row = _img.rows - SAFE_ROW;
    const int real_col = _img.cols - SAFE_COL;

    std::size_t max_count = 0;
    if (real_row < 7 || real_col < 7) return max_count;

    for (int beta : intervals) {
        if (beta < 0 || beta > 255) continue;

        std::size_t count = 0;
        if (beta < 255) {
            for (int y = SAFE_ROW; y < real_row; ++y) {
                for (int x = SAFE_COL; x < real_col; ++x) {
                    if (((y + x) & 1) != layer) continue;

                    const cv::Vec3b& pixel = _img.at<cv::Vec3b>(y, x);
                    const uchar val = pixel[ch];
                    if (val != beta - 1) continue;

                    const int e = calculate_prediction_error(ch, y, x);
                    if (e == b) ++count;
                }
            }
        }
        if (count > max_count) max_count = count;
    }
    return max_count;
}