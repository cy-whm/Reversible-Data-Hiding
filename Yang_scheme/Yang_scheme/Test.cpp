// rdh_brg.cpp  (single-file demo)
// C++17, OpenCV 4.x, Eigen 3.x
// Optional: define USE_ZLIB and link zlib if you want zlib mode.
//
// 功能:
// 1. B-R-G 顺序跨通道预测 + 两层(Cross/Dot)嵌入
// 2. 对每层的溢出位置图(locmap)做压缩: RLE / 算术编码 / zlib(可选)
// 3. 计算 PSNR 和 ΔE00(感知色差)
// 4. 在 main() 里扫多种 payload，打印 payload-PSNR 数据点
// 5. 【新增】将辅助信息(各通道两层的 DT、locmap 压缩长度/原始位数、压缩字节)
//           写入最终图像的“外边框像素 LSB”（按 B→R→G 顺序）

// ================= 压缩策略开关 (只能开你想用的那几个) =================
//
// 如果你想用 Nayuki 的算术编码，就开这个：
#define USE_ARIC 1

// 如果你想用 zlib，就开这个（而且要正确链接 zlib）：
//#define USE_ZLIB 0

// 如果想用轻量级算术编码，就开这个：
//#define USE_ARITH 0

// 如果两个都注释掉：那 ARIC / ZLIB / ARITH 分支都会自动 fallback 到 RLE_ONLY
// ===============================================================

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <random>
#include <vector>
#include <string>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <fstream>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <array>
#include <set>

#ifdef USE_ARIC
#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>
#endif

#ifdef USE_ZLIB
#include <zlib.h>
#endif

namespace fs = std::filesystem;

//--------------------- Debug assert ---------------------
#ifndef NDEBUG
#define DBG_ASSERT(cond, msg) do{ if(!(cond)){ throw std::runtime_error(std::string("Assertion failed: ")+ (msg)); } }while(0)
#else
#define DBG_ASSERT(cond, msg) do{}while(0)
#endif

//--------------------- 常量/角度工具 ---------------------
constexpr double kPI = 3.141592653589793238462643383279502884;
inline double deg2rad(double deg) { return deg * kPI / 180.0; }
inline double rad2deg(double rad) { return rad * 180.0 / kPI; }

static double deg_atan2(double y, double x) {
    double h = rad2deg(std::atan2(y, x));
    if (h < 0.0) h += 360.0;
    return h;
}

//--------------------- BitStream ---------------------
// 我们把待嵌payload当成一串bit来消费(get_bit)
struct BitStream {
    std::vector<uint8_t> bits; // 0/1 序列
    size_t rd = 0;             // 读指针

    void push_bit(uint8_t b) { bits.push_back(b ? 1u : 0u); }
    void push_bits(const std::vector<uint8_t>& v) { bits.insert(bits.end(), v.begin(), v.end()); }

    // 把一串字节按高位在前拆成bit后追加 (比如用来把别的辅助信息塞进来)
    void push_bytes(const std::vector<uint8_t>& bytes) {
        for (uint8_t by : bytes) {
            for (int k = 7; k >= 0; --k)
                bits.push_back((by >> k) & 1u);
        }
    }

    // 还剩多少位可用
    bool has(size_t n) const {
        return rd + n <= bits.size();
    }

    // 取一个bit（debug下越界会直接抛异常，方便发现逻辑错误）
    uint8_t get_bit() {
        DBG_ASSERT(rd < bits.size(), "BitStream::get_bit() out of range");
        return bits[rd++];
    }

    // 把剩余未读位全拿走 (主要是debug用)
    std::vector<uint8_t> drain_all() {
        std::vector<uint8_t> out(bits.begin() + rd, bits.end());
        rd = bits.size();
        return out;
    }

    // 把bit打包成字节 (高位在前)，方便后续压缩器(比如zlib)
    static std::vector<uint8_t> pack_to_bytes(const std::vector<uint8_t>& inbits) {
        std::vector<uint8_t> out((inbits.size() + 7) / 8, 0);
        for (size_t i = 0; i < inbits.size(); ++i) {
            out[i >> 3] |= (inbits[i] & 1u) << (7 - (i & 7));
        }
        return out;
    }

    // 从字节解出bits，bits_count指明要还原多少位
    static std::vector<uint8_t> unpack_bits(const std::vector<uint8_t>& bytes, size_t bits_count) {
        std::vector<uint8_t> out;
        out.reserve(bits_count);
        for (size_t i = 0; i < bits_count; i++) {
            uint8_t b = (bytes[i >> 3] >> (7 - (i & 7))) & 1u;
            out.push_back(b);
        }
        return out;
    }
};

//--------------------- RLE ---------------------
static std::vector<uint8_t> rle_compress_bits(const std::vector<uint8_t>& bits) {
    std::vector<uint8_t> out;
    out.reserve(bits.size() / 4 + 16);
    if (bits.empty()) return out;

    uint8_t cur = bits[0];
    uint32_t run = 1;
    for (size_t i = 1; i < bits.size(); ++i) {
        if (bits[i] == cur && run < 255) ++run;
        else {
            out.push_back(cur);
            out.push_back(uint8_t(run));
            cur = bits[i];
            run = 1;
        }
    }
    out.push_back(cur);
    out.push_back(uint8_t(run));
    return out;
}

static std::vector<uint8_t> rle_decompress_bits(const std::vector<uint8_t>& bytes) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i + 1 < bytes.size(); i += 2) {
        uint8_t v = bytes[i];
        uint8_t run = bytes[i + 1];
        out.insert(out.end(), run, v ? 1u : 0u);
    }
    return out;
}

// ================== 算术编码压缩 (Nayuki aric) ==================
#ifdef USE_ARIC
static std::vector<uint8_t> aric_compress_bytes(const std::vector<uint8_t>& in_bytes) {
    const int EOF_SYMBOL = 256;
    const int SYMBOL_LIMIT = 257;

    std::ostringstream oss(std::ios::binary);
    BitOutputStream bitout(oss);

    std::vector<std::uint32_t> init_freqs(SYMBOL_LIMIT, 1u);
    SimpleFrequencyTable freqs(init_freqs);

    ArithmeticEncoder encoder(32, bitout);

    for (uint8_t b : in_bytes) {
        int sym = static_cast<int>(b);
        encoder.write(freqs, sym);
        freqs.increment(sym);
    }
    encoder.write(freqs, EOF_SYMBOL);
    freqs.increment(EOF_SYMBOL);

    encoder.finish();
    bitout.finish();

    std::string bin = oss.str();
    return std::vector<uint8_t>(bin.begin(), bin.end());
}
#endif

#ifdef USE_ZLIB
static std::vector<uint8_t> zlib_compress(const std::vector<uint8_t>& in) {
    uLongf destLen = compressBound(uLong(in.size()));
    std::vector<uint8_t> out(destLen);
    int rc = compress2(out.data(), &destLen, in.data(), uLong(in.size()), Z_BEST_COMPRESSION);
    if (rc != Z_OK) throw std::runtime_error("zlib compress2 failed");
    out.resize(destLen);
    return out;
}

static std::vector<uint8_t> zlib_decompress(const std::vector<uint8_t>& in, size_t orig_size) {
    std::vector<uint8_t> out(orig_size);
    uLongf destLen = uLongf(orig_size);
    int rc = uncompress(out.data(), &destLen, in.data(), uLong(in.size()));
    if (rc != Z_OK) throw std::runtime_error("zlib uncompress failed");
    out.resize(destLen);
    return out;
}
#endif

#ifdef USE_ARITH
// 轻量二元算术编码 (自适应)
static std::vector<uint8_t> arith_compress_bits(const std::vector<uint8_t>& bits) {
    uint32_t low = 0, range = 0xFFFFFFFFu;
    uint32_t f0 = 1, f1 = 1;

    std::vector<uint8_t> coded_bytes;
    coded_bytes.reserve(bits.size() / 2 + 16);

    auto renorm = [&]() {
        while (range <= 0x00FFFFFFu) {
            coded_bytes.push_back(uint8_t(low >> 24));
            low <<= 8; range <<= 8;
        }
        };

    for (uint8_t b : bits) {
        uint32_t total = f0 + f1;
        uint32_t r = range / total;
        if (b == 0) { range = r * f0; f0++; }
        else { low += r * f0; range = r * f1; f1++; }
        renorm();
        if (f0 + f1 >= (1u << 15)) {
            f0 = (f0 + 1) >> 1; if (!f0) f0 = 1;
            f1 = (f1 + 1) >> 1; if (!f1) f1 = 1;
        }
    }
    for (int i = 0; i < 4; i++) { coded_bytes.push_back(uint8_t(low >> 24)); low <<= 8; }

    std::vector<uint8_t> out; out.reserve(4 + coded_bytes.size());
    uint32_t nbits = static_cast<uint32_t>(bits.size());
    out.push_back(uint8_t((nbits >> 0) & 0xFF));
    out.push_back(uint8_t((nbits >> 8) & 0xFF));
    out.push_back(uint8_t((nbits >> 16) & 0xFF));
    out.push_back(uint8_t((nbits >> 24) & 0xFF));
    out.insert(out.end(), coded_bytes.begin(), coded_bytes.end());
    return out;
}
#endif

//--------------------- 质量指标: PSNR ---------------------
static double psnr_u8(const cv::Mat& a, const cv::Mat& b) {
    DBG_ASSERT(a.size() == b.size() && a.type() == b.type(), "PSNR input mismatch");
    cv::Mat diff; cv::absdiff(a, b, diff);
    diff.convertTo(diff, CV_32F);
    diff = diff.mul(diff);
    cv::Scalar s = cv::sum(diff);
    double sumsq = 0.0; for (int c = 0; c < diff.channels(); ++c) sumsq += s[c];
    double mse = sumsq / (diff.total() * diff.channels());
    if (mse <= 1e-12) return 99.0;
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

//--------------------- ΔE00 (CIEDE2000) ---------------------
static inline double pivot_rgb(double u) {
    u /= 255.0;
    return (u <= 0.04045) ? (u / 12.92) : std::pow((u + 0.055) / 1.055, 2.4);
}

static void rgb2xyz(uint8_t R, uint8_t G, uint8_t B, double& X, double& Y, double& Z) {
    double r = pivot_rgb(R), g = pivot_rgb(G), b = pivot_rgb(B);
    X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375;
    Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041;
    X *= 100.0; Y *= 100.0; Z *= 100.0;
}

static inline double f_xyz(double t) {
    const double e = 216.0 / 24389.0;
    const double k = 24389.0 / 27.0;
    return (t > e) ? std::cbrt(t) : (t * k + 16.0) / 116.0;
}

static void xyz2lab(double X, double Y, double Z, double& L, double& a, double& b) {
    const double Xn = 95.047, Yn = 100.0, Zn = 108.883;
    double fx = f_xyz(X / Xn);
    double fy = f_xyz(Y / Yn);
    double fz = f_xyz(Z / Zn);
    L = 116.0 * fy - 16.0;
    a = 500.0 * (fx - fy);
    b = 200.0 * (fy - fz);
}

static void rgb2lab(uint8_t R, uint8_t G, uint8_t B, double& L, double& a, double& b) {
    double X, Y, Z;
    rgb2xyz(R, G, B, X, Y, Z);
    xyz2lab(X, Y, Z, L, a, b);
}

static double deltaE2000(const cv::Vec3b& c1, const cv::Vec3b& c2) {
    double L1, a1, b1, L2, a2, b2;
    rgb2lab(c1[2], c1[1], c1[0], L1, a1, b1);
    rgb2lab(c2[2], c2[1], c2[0], L2, a2, b2);

    const double C1 = std::hypot(a1, b1);
    const double C2 = std::hypot(a2, b2);
    const double Cbar = 0.5 * (C1 + C2);
    const double Cbar7 = std::pow(Cbar, 7.0);
    const double G = 0.5 * (1.0 - std::sqrt(Cbar7 / (Cbar7 + std::pow(25.0, 7.0))));
    const double a1p = (1.0 + G) * a1;
    const double a2p = (1.0 + G) * a2;
    const double C1p = std::hypot(a1p, b1);
    const double C2p = std::hypot(a2p, b2);

    const double h1p = (std::abs(a1p) < 1e-15 && std::abs(b1) < 1e-15) ? 0.0 : deg_atan2(b1, a1p);
    const double h2p = (std::abs(a2p) < 1e-15 && std::abs(b2) < 1e-15) ? 0.0 : deg_atan2(b2, a2p);

    const double dLp = L2 - L1;
    const double dCp = C2p - C1p;

    double dhp;
    double hdiff = h2p - h1p;
    if (C1p * C2p == 0.0) dhp = 0.0;
    else {
        if (std::abs(hdiff) <= 180.0) dhp = hdiff;
        else                           dhp = (hdiff > 180.0) ? (hdiff - 360.0) : (hdiff + 360.0);
    }
    const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(deg2rad(dhp * 0.5));

    const double Lbarp = 0.5 * (L1 + L2);
    const double Cbarp = 0.5 * (C1p + C2p);

    double hbarp;
    if (C1p * C2p == 0.0) hbarp = h1p + h2p;
    else {
        if (std::abs(hdiff) <= 180.0) hbarp = 0.5 * (h1p + h2p);
        else                           hbarp = 0.5 * (h1p + h2p + ((h1p + h2p < 360.0) ? 360.0 : -360.0));
    }

    const double T = 1.0
        - 0.17 * std::cos(deg2rad(hbarp - 30.0))
        + 0.24 * std::cos(deg2rad(2.0 * hbarp))
        + 0.32 * std::cos(deg2rad(3.0 * hbarp + 6.0))
        - 0.20 * std::cos(deg2rad(4.0 * hbarp - 63.0));

    const double Sl = 1.0 + (0.015 * std::pow(Lbarp - 50.0, 2.0)) / std::sqrt(20.0 + std::pow(Lbarp - 50.0, 2.0));
    const double Sc = 1.0 + 0.045 * Cbarp;
    const double Sh = 1.0 + 0.015 * Cbarp * T;

    const double Rt = -2.0 * std::sqrt(std::pow(Cbarp, 7.0) / (std::pow(Cbarp, 7.0) + std::pow(25.0, 7.0)))
        * std::sin(deg2rad(60.0 * std::exp(-std::pow((hbarp - 275.0) / 25.0, 2.0))));

    const double dE = std::sqrt(
        std::pow(dLp / Sl, 2.0) +
        std::pow(dCp / Sc, 2.0) +
        std::pow(dHp / Sh, 2.0) +
        Rt * (dCp / Sc) * (dHp / Sh)
    );
    return dE;
}

static double mean_deltaE2000(const cv::Mat& a, const cv::Mat& b) {
    DBG_ASSERT(a.size() == b.size() && a.type() == b.type() && a.type() == CV_8UC3, "ΔE input mismatch");
    double sum = 0.0; size_t n = 0;
    for (int y = 0; y < a.rows; ++y) {
        const cv::Vec3b* pa = a.ptr<cv::Vec3b>(y);
        const cv::Vec3b* pb = b.ptr<cv::Vec3b>(y);
        for (int x = 0; x < a.cols; ++x) { sum += deltaE2000(pa[x], pb[x]); ++n; }
    }
    return (n ? sum / double(n) : 0.0);
}

//--------------------- 线性最小二乘预测模型 ---------------------
enum class Layer { Cross = 0, Dot = 1 };

struct LSModel {
    Eigen::Matrix<double, 5, 1> w;
    bool valid = false;
};

static inline bool inside(int x, int y, int w, int h) {
    return (unsigned)x < (unsigned)w && (unsigned)y < (unsigned)h;
}

static inline double rhombus_predict(const cv::Mat& ch, int x, int y) {
    int W = ch.cols, H = ch.rows;
    int xm1 = std::max(0, x - 1), xp1 = std::min(W - 1, x + 1);
    int ym1 = std::max(0, y - 1), yp1 = std::min(H - 1, y + 1);
    double n = ch.at<uint8_t>(ym1, x);
    double s = ch.at<uint8_t>(yp1, x);
    double w = ch.at<uint8_t>(y, xm1);
    double e = ch.at<uint8_t>(y, xp1);
    return (n + s + w + e) / 4.0;
}

// 论文式(7)：局部复杂度 ξ_i^c
static inline double local_complexity_at(const cv::Mat& ch, int x, int y) {
    if (x <= 0 || x >= ch.cols - 1 || y <= 0 || y >= ch.rows - 1) return 1e9;
    int L = ch.at<uint8_t>(y, x - 1);
    int R = ch.at<uint8_t>(y, x + 1);
    int U = ch.at<uint8_t>(y - 1, x);
    int D = ch.at<uint8_t>(y + 1, x);

    double v1 = std::abs(L - U);
    double v2 = std::abs(U - R);
    double v3 = std::abs(R - D);
    double v4 = std::abs(D - L);
    double vbar = (v1 + v2 + v3 + v4) / 4.0;

    double s1 = v1 - vbar, s2 = v2 - vbar, s3 = v3 - vbar, s4 = v4 - vbar;
    return 0.25 * (s1 * s1 + s2 * s2 + s3 * s3 + s4 * s4);
}

static LSModel train_ls_on_set(const cv::Mat& ch, Layer train_set) {
    std::vector<Eigen::Matrix<double, 5, 1>> feats;
    std::vector<double> ys;
    feats.reserve(ch.total() / 2);
    ys.reserve(ch.total() / 2);

    for (int y = 0; y < ch.rows; ++y) {
        for (int x = 0; x < ch.cols; ++x) {
            int parity = ((x ^ y) & 1);
            if ((train_set == Layer::Cross && parity != 0) ||
                (train_set == Layer::Dot && parity != 1)) continue;

            if (x <= 0 || x >= ch.cols - 1 || y <= 0 || y >= ch.rows - 1) continue;

            double N = ch.at<uint8_t>(y - 1, x);
            double S = ch.at<uint8_t>(y + 1, x);
            double W = ch.at<uint8_t>(y, x - 1);
            double E = ch.at<uint8_t>(y, x + 1);

            Eigen::Matrix<double, 5, 1> f; f << N, S, W, E, 1.0;
            feats.push_back(f);
            ys.push_back((double)ch.at<uint8_t>(y, x));
        }
    }

    LSModel m;
    if (feats.size() < 16) { m.valid = false; return m; }

    Eigen::MatrixXd X(feats.size(), 5);
    Eigen::VectorXd Y(ys.size());
    for (size_t i = 0; i < feats.size(); ++i) { X.row((int)i) = feats[i]; Y((int)i) = ys[i]; }

    Eigen::VectorXd w = (X.transpose() * X).ldlt().solve(X.transpose() * Y);
    for (int i = 0; i < 5; i++) m.w(i) = w(i);
    m.valid = true;
    return m;
}

static inline double predict_with_ls_or_rhombus(const cv::Mat& ch, const LSModel& m, int x, int y) {
    if (m.valid && x > 0 && x < ch.cols - 1 && y>0 && y < ch.rows - 1) {
        double N = ch.at<uint8_t>(y - 1, x);
        double S = ch.at<uint8_t>(y + 1, x);
        double W = ch.at<uint8_t>(y, x - 1);
        double E = ch.at<uint8_t>(y, x + 1);
        Eigen::Matrix<double, 5, 1> f; f << N, S, W, E, 1.0;
        double v = (f.transpose() * m.w)(0, 0);
        return std::clamp(v, 0.0, 255.0);
    }
    return rhombus_predict(ch, x, y);
}

// 预测误差记录
struct PredErr {
    std::vector<int> xs, ys;
    std::vector<double> e;
    std::vector<int> order;       // ξ^L 升序
    std::vector<double> comp;     // ξ_i^c
};

static PredErr compute_prediction_errors(const cv::Mat& ch, Layer target, const LSModel& model) {
    PredErr pe;
    for (int y = 0; y < ch.rows; ++y) {
        for (int x = 0; x < ch.cols; ++x) {
            int parity = ((x ^ y) & 1);
            if ((target == Layer::Cross && parity != 0) ||
                (target == Layer::Dot && parity != 1)) continue;

            double xhat = predict_with_ls_or_rhombus(ch, model, x, y);
            double err = (double)ch.at<uint8_t>(y, x) - xhat;

            pe.xs.push_back(x);
            pe.ys.push_back(y);
            pe.e.push_back(err);
            pe.comp.push_back(local_complexity_at(ch, x, y));
        }
    }
    int n = (int)pe.e.size();
    pe.order.resize(n);
    std::iota(pe.order.begin(), pe.order.end(), 0);
    return pe;
}

// 构建 ξ^L 排序
static void build_complexity_order(PredErr& cur, const PredErr& ref1, const PredErr& ref2) {
    auto key = [](int x, int y) { return (uint64_t(uint32_t(y)) << 32) | uint32_t(x); };

    std::unordered_map<uint64_t, double> c1, c2;
    c1.reserve(ref1.xs.size() * 2);
    c2.reserve(ref2.xs.size() * 2);
    for (int i = 0; i < (int)ref1.xs.size(); ++i) c1[key(ref1.xs[i], ref1.ys[i])] = ref1.comp[i];
    for (int i = 0; i < (int)ref2.xs.size(); ++i) c2[key(ref2.xs[i], ref2.ys[i])] = ref2.comp[i];

    struct Pair { int idx; double L; };
    std::vector<Pair> arr; arr.reserve(cur.xs.size());

    for (int i = 0; i < (int)cur.xs.size(); ++i) {
        uint64_t k = key(cur.xs[i], cur.ys[i]);
        double c_cur = cur.comp[i];
        double r1 = 1e9, r2 = 1e9;
        auto it1 = c1.find(k); if (it1 != c1.end()) r1 = it1->second;
        auto it2 = c2.find(k); if (it2 != c2.end()) r2 = it2->second;

        double Lw = 1.5 * c_cur + r1 + r2;
        arr.push_back({ i, Lw });
    }

    std::sort(arr.begin(), arr.end(), [](const Pair& a, const Pair& b) { return a.L < b.L; });
    cur.order.resize(arr.size());
    for (int i = 0; i < (int)arr.size(); ++i) cur.order[i] = arr[i].idx;
}

//--------------------- DT能量筛选 (Eq.(9)) ---------------------
// 目标：挑出“低能量”的像素索引 (能量 = 其它两个通道误差平方和)
// 注意：
//   1) 不再产生重复索引；
//   2) 至多选 need 个索引，避免“同一批像素被反复修改”导致台阶状 PSNR。
static std::vector<int> select_indices_by_energy_DT(
    const PredErr& cur,
    const PredErr& ref1,
    const PredErr& ref2,
    double& DT_out,
    size_t need,
    double stepDT = 0.5
) {
    std::vector<int> chosen;
    DT_out = 0.0;
    if (need == 0 || cur.e.empty())
        return chosen;

    auto key = [](int x, int y) {
        return (uint64_t(uint32_t(y)) << 32) | uint32_t(x);
        };

    std::unordered_map<uint64_t, int> map1, map2;
    map1.reserve(ref1.xs.size() * 2);
    map2.reserve(ref2.xs.size() * 2);
    for (int i = 0; i < (int)ref1.xs.size(); ++i)
        map1[key(ref1.xs[i], ref1.ys[i])] = i;
    for (int i = 0; i < (int)ref2.xs.size(); ++i)
        map2[key(ref2.xs[i], ref2.ys[i])] = i;

    chosen.reserve(need);
    std::vector<uint8_t> used(cur.e.size(), 0);

    double DT = 0.0;
    while (chosen.size() < need) {
        bool added_this_round = false;
        bool aligned_found = false;   // ★ 新增：本轮有没有找到能在 ref1/ref2 中对齐的像素

        // 按 cur.order 顺序扫描，满足 Di <= DT 的就选
        for (int idx : cur.order) {
            if (chosen.size() >= need)
                break;
            if (idx < 0 || idx >= (int)cur.xs.size())
                continue;
            if (used[idx])
                continue;

            uint64_t k = key(cur.xs[idx], cur.ys[idx]);
            auto it1 = map1.find(k);
            auto it2 = map2.find(k);
            if (it1 == map1.end() || it2 == map2.end())
                continue;

            aligned_found = true;  // ★ 三通道在这个像素坐标上是对齐的

            double er1 = ref1.e[it1->second];
            double er2 = ref2.e[it2->second];
            double Di = er1 * er1 + er2 * er2; // Eq.(9)

            if (Di <= DT) {
                chosen.push_back(idx);
                used[idx] = 1;
                added_this_round = true;
            }
        }

        if (chosen.size() >= need)
            break;

        // ★ 如果连一个对齐的像素都没有，说明再怎么调 DT 也没用，直接退出
        if (!aligned_found)
            break;

        // ★ 有对齐像素但这一轮一个都没选上 -> 说明 DT 太小，增大 DT 再试一轮
        if (!added_this_round) {
            DT += stepDT;
            if (DT > 1e6)
                break;   // 安全兜底，防止极端情况死循环
            continue;
        }

        // 正常情况：本轮选到了一些，但还不够 need，继续放宽 DT
        DT += stepDT;
        if (DT > 1e6)
            break;
    }

    DT_out = DT;
    return chosen;
}

//--------------------- 单通道单层嵌入 ---------------------
struct EmbedResult {
    cv::Mat ch_marked;
    std::vector<uint8_t> locmap_bits; // 1=overflow
    size_t used_bits = 0;
    double DT_used = 0.0;
};

static inline bool write_pee_pixel(uint8_t& x, double xhat, double e, uint8_t b) {
    double xprime = xhat + 2.0 * e + double(b);
    int v = int(std::lround(xprime));
    if (v < 0 || v > 255) return true;
    x = (uint8_t)v;
    return false;
}

//--------------------- 单通道单层嵌入 ---------------------
// 规则：x' = x_hat + 2*e + b     (Eq.(12))
// 如果溢出(超0..255) => 标记到locmap，但回退那一位(不消耗payload)
static EmbedResult embed_one_channel_layer(
    const cv::Mat& ch_in,
    const PredErr& cur,
    const PredErr& r1,
    const PredErr& r2,
    BitStream& payload_bits,
    size_t max_pixels_for_layer
) {
    EmbedResult er;
    er.ch_marked = ch_in.clone();

    // 当前剩余可用 bit 数
    size_t bits_left = 0;
    if (payload_bits.bits.size() > payload_bits.rd)
        bits_left = payload_bits.bits.size() - payload_bits.rd;

    // 本层最多尝试嵌入的 bit 数（＝像素数上限 ∧ 剩余 bit）
    size_t need = std::min(max_pixels_for_layer, bits_left);

    // 如果没 bit 了，或者当前层没有可用预测误差，直接返回
    if (need == 0 || cur.e.empty()) {
        er.DT_used = 0.0;
        return er;
    }

    double DT = 0.0;
    auto indices = select_indices_by_energy_DT(
        cur, r1, r2,
        DT, need, 0.5
    );
    er.DT_used = DT;
    er.locmap_bits.reserve(indices.size());

    size_t used_here = 0;

    for (size_t k = 0; k < indices.size(); ++k) {
        if (used_here >= need)
            break;
        if (!payload_bits.has(1))
            break;   // 没有 bit 了，提前结束

        int i = indices[k];
        int x = cur.xs[i];
        int y = cur.ys[i];
        double e = cur.e[i];

        // 原像素=er.ch_marked(y,x)，xhat = x - e
        double xhat = (double)er.ch_marked.at<uint8_t>(y, x) - e;

        uint8_t& px = er.ch_marked.at<uint8_t>(y, x);
        uint8_t b = payload_bits.get_bit();

        bool overflow = write_pee_pixel(px, xhat, e, b);
        er.locmap_bits.push_back(overflow ? 1u : 0u);

        if (overflow) {
            // 回退该位 -> 不计入used_bits，像素也没被修改（write_pee_pixel 溢出时不会写）
            payload_bits.rd--; // 把读指针往回退1，相当于“没用掉这位”
        }
        else {
            er.used_bits++;
            used_here++;
        }
    }

    return er;
}

//--------------------- 每个通道的辅助信息记录 ---------------------
struct AuxChannel {
    double DT_layer1 = 0.0;
    double DT_layer2 = 0.0;
    size_t payload_used = 0;

    std::vector<uint8_t> locmap1;
    std::vector<uint8_t> locmap2;

    std::vector<uint8_t> locmap1_c;
    std::vector<uint8_t> locmap2_c;
};

struct EmbedAllResult {
    cv::Mat marked_bgr;
    size_t payload_used_total = 0;
    double E00_mean = 0.0;
    double psnr = 0.0;

    AuxChannel auxB, auxR, auxG;

    // 新增：辅助信息统计
    size_t aux_total_bits = 0;
    size_t border_capacity_bits = 0;
};

//--------------------- 压缩模式 ---------------------
enum class CompressionMode {
    ARIC = 0,
    ZLIB = 1,
    ARITH = 2
    // RLE_ONLY = 默认
};

// --- 小工具：LE 写整数到字节数组 ---
static inline void append_u16_le(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(uint8_t(x & 0xFF));
    v.push_back(uint8_t((x >> 8) & 0xFF));
}
static inline void append_u32_le(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(uint8_t(x & 0xFF));
    v.push_back(uint8_t((x >> 8) & 0xFF));
    v.push_back(uint8_t((x >> 16) & 0xFF));
    v.push_back(uint8_t((x >> 24) & 0xFF));
}

// --- 将字节流按 MSB-first 展开成 bit 序列 ---
static std::vector<uint8_t> bytes_to_bits_msb_first(const std::vector<uint8_t>& bytes) {
    std::vector<uint8_t> bits;
    bits.reserve(bytes.size() * 8);
    for (uint8_t b : bytes) {
        for (int k = 7; k >= 0; --k) {
            bits.push_back((b >> k) & 1u);
        }
    }
    return bits;
}

// --- 计算边框像素索引（不重复拐角） ---
static std::vector<std::pair<int, int>> border_coords(int W, int H) {
    std::vector<std::pair<int, int>> idx;
    if (W < 2 || H < 2) return idx;
    idx.reserve(2 * (W + H) - 4);
    // top
    for (int x = 0; x < W; x++) idx.emplace_back(x, 0);
    // right
    for (int y = 1; y < H - 1; y++) idx.emplace_back(W - 1, y);
    // bottom
    for (int x = W - 1; x >= 0; x--) idx.emplace_back(x, H - 1);
    // left
    for (int y = H - 2; y >= 1; y--) idx.emplace_back(0, y);
    return idx;
}

// --- 将比特写入边框像素的 LSB（按像素 B→R→G 顺序，每像素最多 3 bit） ---
static size_t embed_bits_to_border_LSB(cv::Mat& bgr, const std::vector<uint8_t>& bits) {
    DBG_ASSERT(bgr.type() == CV_8UC3, "embed_bits_to_border_LSB expects 8UC3");
    const int W = bgr.cols, H = bgr.rows;
    auto coords = border_coords(W, H);
    size_t cap_bits = coords.size() * 3; // 每像素 B,R,G 各 1bit
    if (bits.size() > cap_bits) {
        throw std::runtime_error("边框 LSB 容量不足，无法写入全部辅助信息。");
    }
    size_t wr = 0;
    for (auto [x, y] : coords) {
        cv::Vec3b& px = bgr.at<cv::Vec3b>(y, x);
        // 按 B, R, G 的顺序写入 LSB
        if (wr < bits.size()) { px[0] = uint8_t((px[0] & 0xFE) | (bits[wr++] & 1)); }
        if (wr < bits.size()) { px[2] = uint8_t((px[2] & 0xFE) | (bits[wr++] & 1)); }
        if (wr < bits.size()) { px[1] = uint8_t((px[1] & 0xFE) | (bits[wr++] & 1)); }
        if (wr >= bits.size()) break;
    }
    return wr;
}

static AuxChannel compress_locmaps(const AuxChannel& a, CompressionMode mode) {
    AuxChannel out = a;

    switch (mode) {
    case CompressionMode::ARIC: {
#ifdef USE_ARIC
        // 先把 bit 打包成字节，再压缩：压缩效果更稳定
        auto bytes1 = BitStream::pack_to_bytes(a.locmap1);
        auto bytes2 = BitStream::pack_to_bytes(a.locmap2);
        out.locmap1_c = aric_compress_bytes(bytes1);
        out.locmap2_c = aric_compress_bytes(bytes2);
        break;
#endif
    }
    case CompressionMode::ZLIB: {
#ifdef USE_ZLIB
        auto bytes1 = BitStream::pack_to_bytes(a.locmap1);
        auto bytes2 = BitStream::pack_to_bytes(a.locmap2);
        out.locmap1_c = zlib_compress(bytes1);
        out.locmap2_c = zlib_compress(bytes2);
#endif
        break;
    }
    case CompressionMode::ARITH: {
#ifdef USE_ARITH
        out.locmap1_c = arith_compress_bits(a.locmap1);
        out.locmap2_c = arith_compress_bits(a.locmap2);
#endif
        break;
    }
    default: {
        out.locmap1_c = rle_compress_bits(a.locmap1);
        out.locmap2_c = rle_compress_bits(a.locmap2);
        break;
    }
    }

    return out;
}

// --- 打包辅助信息为字节流（包含基本元数据 + 压缩 locmap 字节）---
// 头部布局（LE）：
// [4B magic 'B''R''G''1'] [2B ver=1]
// 对每通道(顺序 B,R,G)写：
//   [2B dt1_units] [2B dt2_units]
//   [4B loc1_c_bytes] [4B loc1_bits] [4B loc2_c_bytes] [4B loc2_bits]
// 紧接着顺序附上所有压缩字节：B.lm1_c, B.lm2_c, R.lm1_c, R.lm2_c, G.lm1_c, G.lm2_c
static std::vector<uint8_t> build_aux_bytes(const AuxChannel& B, const AuxChannel& R, const AuxChannel& G) {
    auto write_one = [](std::vector<uint8_t>& out, const AuxChannel& a) {
        // DT 以 0.5 为量化步长存 16bit
        auto q = [](double dt)->uint16_t { return (uint16_t)std::llround(dt / 0.5); };
        append_u16_le(out, q(a.DT_layer1));
        append_u16_le(out, q(a.DT_layer2));
        append_u32_le(out, (uint32_t)a.locmap1_c.size());
        append_u32_le(out, (uint32_t)a.locmap1.size()); // 原始位数
        append_u32_le(out, (uint32_t)a.locmap2_c.size());
        append_u32_le(out, (uint32_t)a.locmap2.size());
        };

    std::vector<uint8_t> header;
    header.reserve(4 + 2 + 3 * (2 + 2 + 4 + 4 + 4 + 4));
    // magic
    header.push_back('B'); header.push_back('R'); header.push_back('G'); header.push_back('1');
    // version
    append_u16_le(header, 1);

    // 三通道元信息
    write_one(header, B);
    write_one(header, R);
    write_one(header, G);

    // 拼接数据体
    std::vector<uint8_t> out = header;
    out.insert(out.end(), B.locmap1_c.begin(), B.locmap1_c.end());
    out.insert(out.end(), B.locmap2_c.begin(), B.locmap2_c.end());
    out.insert(out.end(), R.locmap1_c.begin(), R.locmap1_c.end());
    out.insert(out.end(), R.locmap2_c.begin(), R.locmap2_c.end());
    out.insert(out.end(), G.locmap1_c.begin(), G.locmap1_c.end());
    out.insert(out.end(), G.locmap2_c.begin(), G.locmap2_c.end());
    return out;
}

//--------------------- 核心嵌入 (B→R→G 顺序, 两层:Cross 然后 Dot) ---------------------
static EmbedAllResult embed_brg(const cv::Mat& bgr, BitStream payload, CompressionMode comp_mode) {
    DBG_ASSERT(bgr.type() == CV_8UC3, "Expect 8UC3 image");

    cv::Mat split_[3]; cv::split(bgr, split_);
    cv::Mat B = split_[0].clone();
    cv::Mat G = split_[1].clone();
    cv::Mat R = split_[2].clone();

    // ====== 载荷均分：L1->Cross 层, L2->Dot 层 ======
    const size_t total_bits = payload.bits.size();
    const size_t half1 = total_bits / 2;
    const size_t half2 = total_bits - half1;

    BitStream payload_L1, payload_L2;
    if (total_bits) {
        std::vector<uint8_t> first(payload.bits.begin(), payload.bits.begin() + half1);
        std::vector<uint8_t> second(payload.bits.begin() + half1, payload.bits.end());
        payload_L1.push_bits(first);
        payload_L2.push_bits(second);
    }

    EmbedAllResult res;
    res.marked_bgr = bgr.clone();

    // run_one_layer 现在接收“该层的 payload”
    auto run_one_layer = [&](Layer layer, BitStream& layer_payload, AuxChannel& auxB, AuxChannel& auxR, AuxChannel& auxG) {
        Layer train_set = (layer == Layer::Cross ? Layer::Dot : Layer::Cross);

        auto train_predict = [&](const cv::Mat& ch, Layer tr, Layer tg) {
            LSModel m = train_ls_on_set(ch, tr);
            return compute_prediction_errors(ch, tg, m);
            };

        PredErr pB = train_predict(B, train_set, layer);
        PredErr pR = train_predict(R, train_set, layer);
        PredErr pG = train_predict(G, train_set, layer);

        size_t capB = pB.e.size() / 2;
        size_t capR = pR.e.size() / 2;
        size_t capG = pG.e.size() / 2;

        auto add_loc = [&](AuxChannel& aux, const std::vector<uint8_t>& lm, double DT_used) {
            if (layer == Layer::Cross) { aux.locmap1.insert(aux.locmap1.end(), lm.begin(), lm.end()); aux.DT_layer1 = DT_used; }
            else { aux.locmap2.insert(aux.locmap2.end(), lm.begin(), lm.end()); aux.DT_layer2 = DT_used; }
            };

        // ---- B ----
        build_complexity_order(pB, pR, pG);
        {
            auto er = embed_one_channel_layer(B, pB, pR, pG, layer_payload, capB);
            add_loc(auxB, er.locmap_bits, er.DT_used);
            auxB.payload_used += er.used_bits;
            B = er.ch_marked.clone();
        }

        // 重新估计后续
        pB = train_predict(B, train_set, layer);
        pR = train_predict(R, train_set, layer);
        pG = train_predict(G, train_set, layer);

        // ---- R ----
        build_complexity_order(pR, pB, pG);
        {
            auto er = embed_one_channel_layer(R, pR, pB, pG, layer_payload, capR);
            add_loc(auxR, er.locmap_bits, er.DT_used);
            auxR.payload_used += er.used_bits;
            R = er.ch_marked.clone();
        }

        // 再次更新
        pB = train_predict(B, train_set, layer);
        pR = train_predict(R, train_set, layer);
        pG = train_predict(G, train_set, layer);

        // ---- G ----
        build_complexity_order(pG, pB, pR);
        {
            auto er = embed_one_channel_layer(G, pG, pB, pR, layer_payload, capG);
            add_loc(auxG, er.locmap_bits, er.DT_used);
            auxG.payload_used += er.used_bits;
            G = er.ch_marked.clone();
        }
        };

    // 先 Cross 用前半载荷，再 Dot 用后半载荷
    run_one_layer(Layer::Cross, payload_L1, res.auxB, res.auxR, res.auxG);
    run_one_layer(Layer::Dot, payload_L2, res.auxB, res.auxR, res.auxG);

    // 压缩位置图（注意：ARIC 路径已改为先打包为字节再压缩）
    res.auxB = compress_locmaps(res.auxB, comp_mode);
    res.auxR = compress_locmaps(res.auxR, comp_mode);
    res.auxG = compress_locmaps(res.auxG, comp_mode);

    // 合成输出
    cv::Mat outBGR; { cv::Mat chs[3] = { B, G, R }; cv::merge(chs, 3, outBGR); }
    res.marked_bgr = outBGR;

    // 【新增】将辅助信息写入边框 LSB
    // 1) 打包元数据 + 压缩 locmap 字节
    std::vector<uint8_t> aux_bytes = build_aux_bytes(res.auxB, res.auxR, res.auxG);
    // 2) 转换为比特（MSB-first）
    std::vector<uint8_t> aux_bits = bytes_to_bits_msb_first(aux_bytes);
    // 3) 容量统计 + 写入
    auto coords = border_coords(res.marked_bgr.cols, res.marked_bgr.rows);
    res.border_capacity_bits = coords.size() * 3;
    res.aux_total_bits = aux_bits.size();
    if (res.aux_total_bits > res.border_capacity_bits) {
        throw std::runtime_error("辅助信息比特数超过边框 LSB 容量，建议改用更强的压缩或更宽的边框策略。");
    }
    size_t written = embed_bits_to_border_LSB(res.marked_bgr, aux_bits);
    DBG_ASSERT(written == aux_bits.size(), "Aux bits not fully written to border LSB!");

    // 指标
    res.psnr = psnr_u8(bgr, res.marked_bgr);
    res.E00_mean = mean_deltaE2000(bgr, res.marked_bgr);
    res.payload_used_total = payload_L1.rd + payload_L2.rd; // 两层合计

    return res;
}

// 写 CSV (payload_bits, PSNR_dB)
static bool write_curve_csv(const std::string& img_path, const std::vector<std::pair<size_t, double>>& curve_points) {
    fs::path in_path(img_path);
    std::string out_name = in_path.has_stem() ? in_path.stem().string() + "_payload_psnr.csv" : "payload_psnr.csv";
    fs::path out_dir = fs::current_path();
    fs::path out_path = out_dir / out_name;

    std::ofstream outFile(out_path.string());
    if (!outFile.is_open()) {
        std::cerr << "写CSV失败，无法打开文件: " << out_path << "\n";
        return false;
    }

    outFile << std::fixed << std::setprecision(4);
    outFile << "payload_bits,PSNR_dB\n";
    for (const auto& pt : curve_points) outFile << pt.first << "," << pt.second << "\n";
    outFile.close();
    std::cout << "CSV 已保存到: " << out_path << "\n";
    return true;
}

//--------------------- 随机bit载荷生成 ---------------------
static std::vector<uint8_t> random_payload_bits(size_t n, uint32_t seed = 123) {
    std::vector<uint8_t> v; v.reserve(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0, 1);
    for (size_t i = 0; i < n; ++i) v.push_back((uint8_t)d(rng));
    return v;
}

//--------------------- main(): sweep 多载荷 ---------------------
int main() {
    // ====== 配置区 ======
    std::string inpath = "D:\\RDH_clean_repo\\Standard\\ZeldaColor_cropped.png";
    bool save_marked_image = false;

    CompressionMode comp_mode = CompressionMode::ARIC;
    // CompressionMode comp_mode = CompressionMode::ZLIB;
    // CompressionMode comp_mode = CompressionMode::ARITH;

    size_t payload_start = 10000;
    size_t payload_end = 103000;
    size_t payload_step = 1000;
    // ====== 结束配置 ======

    cv::Mat bgr = cv::imread(inpath, cv::IMREAD_COLOR);
    if (bgr.empty()) { std::cerr << "Cannot read image: " << inpath << "\n"; return 1; }
    if (bgr.type() != CV_8UC3) { std::cerr << "Expect 8-bit 3-channel color image\n"; return 1; }

    std::cout << std::fixed << std::setprecision(4);

    std::vector<std::pair<size_t, double>> sweep_results;
    sweep_results.reserve((payload_end - payload_start) / payload_step + 4);

    for (size_t payload_bits = payload_start; payload_bits <= payload_end; payload_bits += payload_step) {
        BitStream payload; payload.push_bits(random_payload_bits(payload_bits));

        auto res = embed_brg(bgr, payload, comp_mode);

        if (save_marked_image) {
            namespace fs = std::filesystem;
            fs::path in_path(inpath);
            std::string stem = in_path.stem().string();
            fs::path out_dir = fs::current_path();
            std::string base_name = stem + "_marked_" + std::to_string(payload_bits) + "b";
            fs::path img_out_path = out_dir / (base_name + ".png");
            fs::path meta_out_path = out_dir / (base_name + ".meta.txt");

            cv::imwrite(img_out_path.string(), res.marked_bgr);

            std::ofstream ofs(meta_out_path.string());
            if (ofs) {
                ofs << std::fixed << std::setprecision(4);
                ofs << "input=" << inpath << "\n";
                ofs << "output=" << img_out_path.string() << "\n";
                ofs << "width=" << bgr.cols << "\n";
                ofs << "height=" << bgr.rows << "\n";
                ofs << "payload_req_bits=" << payload_bits << "\n";
                ofs << "payload_used_bits=" << res.payload_used_total << "\n";
                ofs << "psnr_db=" << res.psnr << "\n";
                ofs << "mean_deltaE00=" << res.E00_mean << "\n";
                ofs << "aux_total_bits=" << res.aux_total_bits << "\n";
                ofs << "border_capacity_bits=" << res.border_capacity_bits << "\n";

                auto dump_aux = [&](const char* name, const AuxChannel& a) {
                    ofs << "[" << name << "] "
                        << "DT1=" << a.DT_layer1
                        << ", DT2=" << a.DT_layer2
                        << ", locmap1_bits=" << a.locmap1.size()
                        << ", locmap1_c_bytes=" << a.locmap1_c.size()
                        << ", locmap2_bits=" << a.locmap2.size()
                        << ", locmap2_c_bytes=" << a.locmap2_c.size()
                        << "\n";
                    };
                dump_aux("B", res.auxB);
                dump_aux("R", res.auxR);
                dump_aux("G", res.auxG);
            }

            std::cout << "Saved marked image & meta for payload=" << payload_bits
                << "\n  -> " << img_out_path.string()
                << "\n  -> " << meta_out_path.string() << "\n";
        }

        sweep_results.push_back({ payload_bits, res.psnr });

        std::cout << "[payload=" << payload_bits << " bits] "
            << "PSNR=" << res.psnr << " dB, "
            << "ΔE00=" << res.E00_mean << ", "
            << "used_bits=" << res.payload_used_total << ", "
            << "aux_bits=" << res.aux_total_bits
            << " / border_cap=" << res.border_capacity_bits << "\n";
    }

    bool ok = write_curve_csv(inpath, sweep_results);
    if (!ok) std::cerr << "警告: CSV写入失败。\n";

    std::cout << "\n=== Curve data (payload_bits  PSNR_dB) ===\n";
    for (auto& pr : sweep_results) std::cout << pr.first << "  " << pr.second << "\n";
    return 0;
}