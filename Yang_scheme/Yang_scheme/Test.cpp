// rdh_brg.cpp  (single-file demo)
// C++17, OpenCV 4.x, Eigen 3.x
// Optional: define USE_ZLIB and link zlib if you want zlib mode.
//
// 功能:
// 1. B-R-G 顺序跨通道预测 + 两层(Cross/Dot)嵌入
// 2. 对每层的溢出位置图(locmap)做压缩: RLE / 算术编码 / zlib(可选)
// 3. 计算 PSNR 和 ΔE00(感知色差)
// 4. 在 main() 里扫多种 payload，打印 payload-PSNR 数据点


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


// OpenCV / Eigen / STL 等你现有的头文件...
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
#include <sstream>    // 下面的算术编码会用到
#include <array>
#include <set>

// ---- Nayuki arithmetic coding 头文件（只有在 USE_ARIC 时才需要编译）----
#ifdef USE_ARIC
#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>
#endif

// ---- zlib 头文件（只有在 USE_ZLIB 时才需要编译）----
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

// atan2 -> 角度[0,360)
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

    bool has(size_t n) const { return (bits.size() - rd) >= n; }

    uint8_t get_bit() {
        return rd < bits.size() ? bits[rd++] : 0;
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


//--------------------- RLE (非常简单的游程编码) ---------------------
static std::vector<uint8_t> rle_compress_bits(const std::vector<uint8_t>& bits) {
    std::vector<uint8_t> out;
    out.reserve(bits.size() / 4 + 16);
    if (bits.empty()) return out;

    uint8_t cur = bits[0];
    uint32_t run = 1;
    for (size_t i = 1; i < bits.size(); ++i) {
        if (bits[i] == cur && run < 255) {
            ++run;
        }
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


//--------------------- (可选) zlib 包装 ---------------------
// ================== 算术编码压缩 (Nayuki aric) ==================
#ifdef USE_ARIC
static std::vector<uint8_t> aric_compress_bytes(const std::vector<uint8_t>& in_bytes) {

    // 我们定义符号：
    //   0..255 : 实际的字节值
    //   256    : EOF 结束标记
    const int EOF_SYMBOL = 256;
    const int SYMBOL_LIMIT = 257;  // 0..256 共 257 个符号

    // 把编码结果写到内存里的比特流
    std::ostringstream oss(std::ios::binary);
    BitOutputStream bitout(oss);

    // 1) 先准备初始频率表，全是1
    //    注意：SimpleFrequencyTable 期望的是 vector<uint32_t> / vector<std::uint32_t>
    std::vector<std::uint32_t> init_freqs(SYMBOL_LIMIT, 1u);

    // 用这张表构造可变频率模型
    SimpleFrequencyTable freqs(init_freqs);

    // 2) 创建算术编码器
    //    按 Nayuki 的例子，32 位 state 足够
    ArithmeticEncoder encoder(32, bitout);

    // 3) 把真实数据逐字节编码
    for (uint8_t b : in_bytes) {
        int sym = static_cast<int>(b);  // 0..255

        encoder.write(freqs, sym);      // 用当前频率表编码该符号
        freqs.increment(sym);           // 自适应：把这个符号的频率+1
    }

    // 4) 写入 EOF 符号，表示流结束
    encoder.write(freqs, EOF_SYMBOL);
    freqs.increment(EOF_SYMBOL);

    // 5) 结束编码并冲刷缓冲
    encoder.finish();
    bitout.finish();

    // 6) 取出压缩后的字节序列作为返回值
    std::string bin = oss.str();
    return std::vector<uint8_t>(bin.begin(), bin.end());
}
#endif


#ifdef USE_ZLIB
#include <zlib.h>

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
//--------------------- 轻量二元算术编码 (自适应) ---------------------
// 压缩对象：std::vector<uint8_t> bits (每个元素是0或1)
// 思路：典型 range coder 风格，针对二元字母表{0,1}自适应更新频率。
// 输出格式： [4字节 little-endian 原始bit数] + 压缩字节流
//
// 说明：这里只实现 encode。解码端以后需要对称的 arith_decompress_bits()
// 根据同样的建模(起始freq0=freq1=1, 频率累加并定期折半)做逆过程即可。
static std::vector<uint8_t> arith_compress_bits(const std::vector<uint8_t>& bits) {
    // range coder variables
    uint32_t low = 0;
    uint32_t range = 0xFFFFFFFFu;

    // 自适应频率表 f0,f1 至少为1，避免除0
    uint32_t f0 = 1;
    uint32_t f1 = 1;

    std::vector<uint8_t> coded_bytes;
    coded_bytes.reserve(bits.size() / 2 + 16);

    auto renorm = [&]() {
        // 保证range足够大，同时把high位字节输出
        while (range <= 0x00FFFFFFu) {
            coded_bytes.push_back(uint8_t(low >> 24));
            low <<= 8;
            range <<= 8;
        }
        };

    for (uint8_t b : bits) {
        uint32_t total = f0 + f1;         // 总频率
        uint32_t r = range / total;   // 区间份额

        if (b == 0) {
            // [low, low + r*f0)
            range = r * f0;
            // low unchanged
            f0++;
        }
        else {
            // [low + r*f0, low + r*(f0+f1))
            low += r * f0;
            range = r * f1;
            f1++;
        }

        renorm();

        // 防止频率无限增大，定期折半
        if (f0 + f1 >= (1u << 15)) {
            f0 = (f0 + 1) >> 1;
            f1 = (f1 + 1) >> 1;
            if (f0 == 0) f0 = 1;
            if (f1 == 0) f1 = 1;
        }
    }

    // 结束时把low的高4字节冲出来，保证解码器能落在区间里
    for (int i = 0; i < 4; i++) {
        coded_bytes.push_back(uint8_t(low >> 24));
        low <<= 8;
    }

    // 在最前面写入原始bit长度(小端4字节)
    std::vector<uint8_t> out;
    out.reserve(4 + coded_bytes.size());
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
// 改进版: 对3通道全部平方误差求和，再除以(像素数*通道数)
static double psnr_u8(const cv::Mat& a, const cv::Mat& b) {
    DBG_ASSERT(a.size() == b.size() && a.type() == b.type(), "PSNR input mismatch");
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    diff.convertTo(diff, CV_32F);
    diff = diff.mul(diff);

    cv::Scalar s = cv::sum(diff);  // s[0]+s[1]+s[2] 是所有通道的平方误差和
    double sumsq = 0.0;
    for (int c = 0; c < diff.channels(); ++c) sumsq += s[c];

    double mse = sumsq / (diff.total() * diff.channels());
    if (mse <= 1e-12) return 99.0;
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}


//--------------------- ΔE00 (CIEDE2000) ---------------------
// sRGB->XYZ->Lab，然后用标准CIEDE2000公式
// (kL=kC=kH=1)
static inline double pivot_rgb(double u) {
    // sRGB gamma expansion
    u /= 255.0;
    return (u <= 0.04045) ? (u / 12.92) : std::pow((u + 0.055) / 1.055, 2.4);
}

static void rgb2xyz(uint8_t R, uint8_t G, uint8_t B,
    double& X, double& Y, double& Z) {
    double r = pivot_rgb(R), g = pivot_rgb(G), b = pivot_rgb(B);
    // sRGB D65 matrix
    X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375;
    Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041;
    // Scale to 0..100
    X *= 100.0; Y *= 100.0; Z *= 100.0;
}

static inline double f_xyz(double t) {
    const double e = 216.0 / 24389.0;
    const double k = 24389.0 / 27.0;
    return (t > e) ? std::cbrt(t) : (t * k + 16.0) / 116.0;
}

static void xyz2lab(double X, double Y, double Z,
    double& L, double& a, double& b) {
    // D65 2°
    const double Xn = 95.047, Yn = 100.0, Zn = 108.883;
    double fx = f_xyz(X / Xn);
    double fy = f_xyz(Y / Yn);
    double fz = f_xyz(Z / Zn);
    L = 116.0 * fy - 16.0;
    a = 500.0 * (fx - fy);
    b = 200.0 * (fy - fz);
}

static void rgb2lab(uint8_t R, uint8_t G, uint8_t B,
    double& L, double& a, double& b) {
    double X, Y, Z;
    rgb2xyz(R, G, B, X, Y, Z);
    xyz2lab(X, Y, Z, L, a, b);
}

static double deltaE2000(const cv::Vec3b& c1, const cv::Vec3b& c2) {
    // BGR -> Lab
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

    const double h1p = (std::abs(a1p) < 1e-15 && std::abs(b1) < 1e-15)
        ? 0.0 : deg_atan2(b1, a1p);
    const double h2p = (std::abs(a2p) < 1e-15 && std::abs(b2) < 1e-15)
        ? 0.0 : deg_atan2(b2, a2p);

    const double dLp = L2 - L1;
    const double dCp = C2p - C1p;

    double dhp;
    double hdiff = h2p - h1p;
    if (C1p * C2p == 0.0) {
        dhp = 0.0;
    }
    else {
        if (std::abs(hdiff) <= 180.0) dhp = hdiff;
        else                          dhp = (hdiff > 180.0) ? (hdiff - 360.0) : (hdiff + 360.0);
    }
    const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(deg2rad(dhp * 0.5));

    const double Lbarp = 0.5 * (L1 + L2);
    const double Cbarp = 0.5 * (C1p + C2p);

    double hbarp;
    if (C1p * C2p == 0.0) {
        hbarp = h1p + h2p;
    }
    else {
        if (std::abs(hdiff) <= 180.0) {
            hbarp = 0.5 * (h1p + h2p);
        }
        else {
            hbarp = 0.5 * (h1p + h2p + ((h1p + h2p < 360.0) ? 360.0 : -360.0));
        }
    }

    const double T = 1.0
        - 0.17 * std::cos(deg2rad(hbarp - 30.0))
        + 0.24 * std::cos(deg2rad(2.0 * hbarp))
        + 0.32 * std::cos(deg2rad(3.0 * hbarp + 6.0))
        - 0.20 * std::cos(deg2rad(4.0 * hbarp - 63.0));

    const double Sl = 1.0 + (0.015 * std::pow(Lbarp - 50.0, 2.0))
        / std::sqrt(20.0 + std::pow(Lbarp - 50.0, 2.0));
    const double Sc = 1.0 + 0.045 * Cbarp;
    const double Sh = 1.0 + 0.015 * Cbarp * T;

    const double Rt = -2.0 * std::sqrt(std::pow(Cbarp, 7.0)
        / (std::pow(Cbarp, 7.0) + std::pow(25.0, 7.0)))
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
    DBG_ASSERT(a.size() == b.size() && a.type() == b.type() && a.type() == CV_8UC3,
        "ΔE input mismatch");
    double sum = 0.0;
    size_t n = 0;
    for (int y = 0; y < a.rows; ++y) {
        const cv::Vec3b* pa = a.ptr<cv::Vec3b>(y);
        const cv::Vec3b* pb = b.ptr<cv::Vec3b>(y);
        for (int x = 0; x < a.cols; ++x) {
            sum += deltaE2000(pa[x], pb[x]);
            ++n;
        }
    }
    return (n ? sum / double(n) : 0.0);
}


//--------------------- 线性最小二乘预测模型 ---------------------
enum class Layer { Cross = 0, Dot = 1 };

// 线性模型 w: [N,S,W,E,Bias]^T
struct LSModel {
    Eigen::Matrix<double, 5, 1> w;
    bool valid = false;
};

// 辅助小工具(没强用到，但保留以防以后防越界)
static inline bool inside(int x, int y, int w, int h) {
    return (unsigned)x < (unsigned)w && (unsigned)y < (unsigned)h;
}

// Fallback 预测器：rhombus (Eq.(6))，用上下左右平均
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

// 用指定 parity set(Cross/Dot) 的像素做最小二乘拟合
static LSModel train_ls_on_set(const cv::Mat& ch, Layer train_set) {
    std::vector<Eigen::Matrix<double, 5, 1>> feats;
    std::vector<double> ys;
    feats.reserve(ch.total() / 2);
    ys.reserve(ch.total() / 2);

    for (int y = 0; y < ch.rows; ++y) {
        for (int x = 0; x < ch.cols; ++x) {
            int parity = ((x ^ y) & 1); // 0:Cross,1:Dot
            if ((train_set == Layer::Cross && parity != 0) ||
                (train_set == Layer::Dot && parity != 1)) {
                continue;
            }

            // 不用边缘，避免脏数据影响LS
            if (x <= 0 || x >= ch.cols - 1 || y <= 0 || y >= ch.rows - 1) continue;

            double N = ch.at<uint8_t>(y - 1, x);
            double S = ch.at<uint8_t>(y + 1, x);
            double W = ch.at<uint8_t>(y, x - 1);
            double E = ch.at<uint8_t>(y, x + 1);

            Eigen::Matrix<double, 5, 1> f;
            f << N, S, W, E, 1.0;

            feats.push_back(f);
            ys.push_back((double)ch.at<uint8_t>(y, x));
        }
    }

    LSModel m;
    if (feats.size() < 16) {
        m.valid = false;
        return m;
    }

    Eigen::MatrixXd X(feats.size(), 5);
    Eigen::VectorXd Y(ys.size());
    for (size_t i = 0; i < feats.size(); ++i) {
        X.row((int)i) = feats[i];
        Y((int)i) = ys[i];
    }

    // v = (X^T X)^(-1) X^T y
    Eigen::VectorXd w = (X.transpose() * X).ldlt().solve(X.transpose() * Y);
    for (int i = 0; i < 5; i++) m.w(i) = w(i);
    m.valid = true;
    return m;
}

// 用LS模型预测，否则rhombus
static inline double predict_with_ls_or_rhombus(const cv::Mat& ch,
    const LSModel& m,
    int x, int y) {
    if (m.valid && x > 0 && x < ch.cols - 1 && y>0 && y < ch.rows - 1) {
        double N = ch.at<uint8_t>(y - 1, x);
        double S = ch.at<uint8_t>(y + 1, x);
        double W = ch.at<uint8_t>(y, x - 1);
        double E = ch.at<uint8_t>(y, x + 1);
        Eigen::Matrix<double, 5, 1> f;
        f << N, S, W, E, 1.0;
        double v = (f.transpose() * m.w)(0, 0);
        return std::clamp(v, 0.0, 255.0);
    }
    return rhombus_predict(ch, x, y);
}

// 预测误差 e = x - xhat ，记录像素坐标
struct PredErr {
    std::vector<int> xs, ys;
    std::vector<double> e;
    std::vector<int> order; // 按 |e| 从小到大排序后的下标
};

static PredErr compute_prediction_errors(const cv::Mat& ch,
    Layer target,
    const LSModel& model) {
    PredErr pe;
    for (int y = 0; y < ch.rows; ++y) {
        for (int x = 0; x < ch.cols; ++x) {
            int parity = ((x ^ y) & 1);
            if ((target == Layer::Cross && parity != 0) ||
                (target == Layer::Dot && parity != 1)) {
                continue;
            }
            double xhat = predict_with_ls_or_rhombus(ch, model, x, y);
            double err = (double)ch.at<uint8_t>(y, x) - xhat;
            pe.xs.push_back(x);
            pe.ys.push_back(y);
            pe.e.push_back(err);
        }
    }
    int n = (int)pe.e.size();
    pe.order.resize(n);
    std::iota(pe.order.begin(), pe.order.end(), 0);
    std::sort(pe.order.begin(), pe.order.end(),
        [&](int i, int j) {
            return std::abs(pe.e[i]) < std::abs(pe.e[j]);
        });
    return pe;
}


//--------------------- DT能量筛选 (Eq.(9)) ---------------------
// 目标：挑出“低能量”的像素索引 (能量 = 其它两个通道误差平方和)
static std::vector<int> select_indices_by_energy_DT(
    const PredErr& cur,
    const PredErr& ref1,
    const PredErr& ref2,
    double& DT_out,
    size_t need,
    double stepDT = 0.5
) {
    // 构建 (x,y)->index 的查表，用来对齐 ref1/ref2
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

    std::vector<int> chosen;
    chosen.reserve(need);

    double DT = 0.0;
    while (chosen.size() < need) {
        for (int idx : cur.order) {
            uint64_t k = key(cur.xs[idx], cur.ys[idx]);
            auto it1 = map1.find(k);
            auto it2 = map2.find(k);
            if (it1 == map1.end() || it2 == map2.end()) continue;

            double er1 = ref1.e[it1->second];
            double er2 = ref2.e[it2->second];
            double Di = er1 * er1 + er2 * er2; // Eq.(9)

            if (Di <= DT)
                chosen.push_back(idx);

            if (chosen.size() >= need) break;
        }

        if (chosen.size() >= need) break;
        DT += stepDT;         // ΔDT默认0.5
        if (DT > 1e6) break;  // 安全兜底
    }

    DT_out = DT;
    return chosen;
}


//--------------------- 单通道单层嵌入 ---------------------
// 规则：x' = x_hat + 2*e + b     (Eq.(12))
// 如果溢出(超0..255) => 标记到locmap，但回退那一位(不消耗payload)
struct EmbedResult {
    cv::Mat ch_marked;
    std::vector<uint8_t> locmap_bits; // 1=overflow
    size_t used_bits = 0;
    double DT_used = 0.0;
};

// 实际写像素，返回是否overflow
static inline bool write_pee_pixel(uint8_t& x,
    double xhat,
    double e,
    uint8_t b) {
    double xprime = xhat + 2.0 * e + double(b);
    int v = int(std::lround(xprime));
    if (v < 0 || v > 255) {
        return true;
    }
    x = (uint8_t)v;
    return false;
}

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

    double DT = 0.0;
    size_t need = std::min(
        max_pixels_for_layer,
        payload_bits.bits.size() - payload_bits.rd
    );
    auto indices = select_indices_by_energy_DT(
        cur, r1, r2,
        DT, need, 0.5
    );
    er.DT_used = DT;
    er.locmap_bits.reserve(indices.size());

    for (size_t k = 0; k < indices.size(); ++k) {
        int i = indices[k];
        int x = cur.xs[i];
        int y = cur.ys[i];
        double e = cur.e[i];
        // 原像素=er.ch_marked(y,x)
        // xhat = x - e
        double xhat = (double)er.ch_marked.at<uint8_t>(y, x) - e;

        uint8_t b = payload_bits.get_bit();
        uint8_t& px = er.ch_marked.at<uint8_t>(y, x);

        bool overflow = write_pee_pixel(px, xhat, e, b);
        er.locmap_bits.push_back(overflow ? 1u : 0u);

        if (overflow) {
            // 回退该位 -> 不计入used_bits
            payload_bits.rd--; // 把读指针往回退1，相当于“没用掉这位”
            // px 此时被写成overflow前的值还是修改后的值？
            // 注意: write_pee_pixel只在成功时改像素。
            // overflow==true时 x没有被写入, px没改, 安全。
        }
        else {
            er.used_bits++;
        }

        if (payload_bits.rd >= payload_bits.bits.size())
            break;
    }
    return er;
}


//--------------------- 每个通道的辅助信息记录 ---------------------
struct AuxChannel {
    double DT_layer1 = 0.0;
    double DT_layer2 = 0.0;
    size_t payload_used = 0;

    // 未压缩溢出位置图(第1层 / 第2层)
    std::vector<uint8_t> locmap1;
    std::vector<uint8_t> locmap2;

    // 压缩后字节流
    std::vector<uint8_t> locmap1_c;
    std::vector<uint8_t> locmap2_c;
};

struct EmbedAllResult {
    cv::Mat marked_bgr;
    size_t payload_used_total = 0;
    double E00_mean = 0.0;
    double psnr = 0.0;

    AuxChannel auxB, auxR, auxG;
};


//--------------------- 压缩模式 ---------------------
enum class CompressionMode {
    ARIC = 0,   // 使用上面自适应二元算术编码
    ZLIB = 1,   // 需要USE_ZLIB
    ARITH = 2   // 使用轻量二元算术编码
    //RLE_ONLY = 默认,  // 使用简单RLE
    
};

// 对单个 AuxChannel 里的 locmap1/locmap2 压缩到 *_c
static AuxChannel compress_locmaps(const AuxChannel& a, CompressionMode mode) {
    AuxChannel out = a;

    switch (mode) {
    case CompressionMode::ARIC: {
#ifdef USE_ARIC
        // 算术编码压缩 (Nayuki aric)
        out.locmap1_c = aric_compress_bytes(a.locmap1);
        out.locmap2_c = aric_compress_bytes(a.locmap2);
        break;
#endif
    }

    case CompressionMode::ZLIB: {
#ifdef USE_ZLIB
        // zlib按字节工作，所以要先把bit打包成字节
        auto bytes1 = BitStream::pack_to_bytes(a.locmap1);
        auto bytes2 = BitStream::pack_to_bytes(a.locmap2);
        out.locmap1_c = zlib_compress(bytes1);
        out.locmap2_c = zlib_compress(bytes2);
#endif
        break;
    }

    case CompressionMode::ARITH: {
#ifdef USE_ARITH
        //  轻量二元算术编码 (自适应)
        out.locmap1_c = arith_compress_bits(a.locmap1);
        out.locmap2_c = arith_compress_bits(a.locmap2);
#endif
        break;
    }

    default: {
        //RLE_ONLY = 0,  // 使用简单RLE
        out.locmap1_c = rle_compress_bits(a.locmap1);
        out.locmap2_c = rle_compress_bits(a.locmap2);
        break;
    }
    }

    return out;
}


//--------------------- 核心嵌入 (B→R→G 顺序, 两层:Cross 然后 Dot) ---------------------
static EmbedAllResult embed_brg(const cv::Mat& bgr,
    BitStream payload,
    CompressionMode comp_mode)
{
    DBG_ASSERT(bgr.type() == CV_8UC3, "Expect 8UC3 image");

    // 拆通道 (OpenCV顺序是 B,G,R)
    cv::Mat split_[3];
    cv::split(bgr, split_);
    cv::Mat B = split_[0].clone();
    cv::Mat G = split_[1].clone();
    cv::Mat R = split_[2].clone();

    EmbedAllResult res;
    res.marked_bgr = bgr.clone(); // 先占位，后面会被真正的 outBGR 覆盖

    // 封装：对一层 (Cross 或 Dot) 依次对 B→R→G 做嵌入
    auto run_one_layer = [&](Layer layer,
        AuxChannel& auxB,
        AuxChannel& auxR,
        AuxChannel& auxG)
        {
            // 对当前这一层，我们的 LS 模型用“另一层”当训练集
            Layer train_set = (layer == Layer::Cross ? Layer::Dot : Layer::Cross);

            auto train_predict = [&](const cv::Mat& ch,
                Layer tr, Layer tg)
                {
                    LSModel m = train_ls_on_set(ch, tr);
                    return compute_prediction_errors(ch, tg, m);
                };

            // 先基于当前的 B/R/G 计算预测误差
            PredErr pB = train_predict(B, train_set, layer);
            PredErr pR = train_predict(R, train_set, layer);
            PredErr pG = train_predict(G, train_set, layer);

            size_t capB = pB.e.size() / 2;
            size_t capR = pR.e.size() / 2;
            size_t capG = pG.e.size() / 2;

            // 小工具：把 locmap_bits / DT_used 记入正确的层槽位
            auto add_loc = [&](AuxChannel& aux,
                const std::vector<uint8_t>& lm,
                double DT_used)
                {
                    if (layer == Layer::Cross) {
                        aux.locmap1.insert(aux.locmap1.end(), lm.begin(), lm.end());
                        aux.DT_layer1 = DT_used;
                    }
                    else {
                        aux.locmap2.insert(aux.locmap2.end(), lm.begin(), lm.end());
                        aux.DT_layer2 = DT_used;
                    }
                };

            // -------- 1) 先嵌 B 通道 --------
            {
                auto er = embed_one_channel_layer(
                    B,      // 当前通道画布
                    pB,     // 该通道自己的预测误差
                    pR,     // 参考1 (这里用 R)
                    pG,     // 参考2 (这里用 G)
                    payload,
                    capB
                );

                // 把位置图/DT写进 auxB
                add_loc(auxB, er.locmap_bits, er.DT_used);
                auxB.payload_used += er.used_bits;

                // ★ 关键：用嵌完的结果覆盖回 B 通道
                B = er.ch_marked.clone();
            }

            // 由于 B 已经被改了，重新计算新的预测误差，供 R / G 后续使用
            pB = train_predict(B, train_set, layer);
            pR = train_predict(R, train_set, layer);
            pG = train_predict(G, train_set, layer);

            // -------- 2) 再嵌 R 通道 --------
            {
                auto er = embed_one_channel_layer(
                    R,      // 当前通道画布
                    pR,     // R 通道自己的预测误差
                    pB,     // 参考1 (这里用更新后的 B)
                    pG,     // 参考2 (这里用 G)
                    payload,
                    capR
                );

                add_loc(auxR, er.locmap_bits, er.DT_used);
                auxR.payload_used += er.used_bits;

                // ★ 写回 R
                R = er.ch_marked.clone();
            }

            // R 也改了，再重新计算一次误差，给 G 用
            pB = train_predict(B, train_set, layer);
            pR = train_predict(R, train_set, layer);
            pG = train_predict(G, train_set, layer);

            // -------- 3) 最后嵌 G 通道 --------
            {
                auto er = embed_one_channel_layer(
                    G,      // 当前通道画布
                    pG,     // G 通道自己的预测误差
                    pB,     // 参考1 (最新 B)
                    pR,     // 参考2 (最新 R)
                    payload,
                    capG
                );

                add_loc(auxG, er.locmap_bits, er.DT_used);
                auxG.payload_used += er.used_bits;

                // ★ 写回 G
                G = er.ch_marked.clone();
            }

            // 注意：payload.rd 已经在 embed_one_channel_layer() 里随着 get_bit() 推进
            // 我们不需要在这里管它；外层会用最终的 payload.rd 统计总用量
        };

    // 先跑 Cross 层，再跑 Dot 层
    run_one_layer(Layer::Cross, res.auxB, res.auxR, res.auxG);
    run_one_layer(Layer::Dot, res.auxB, res.auxR, res.auxG);

    // 压缩 locmap（按你传进来的 comp_mode 决定用哪种压缩/RLE/算术/ZLIB）
    res.auxB = compress_locmaps(res.auxB, comp_mode);
    res.auxR = compress_locmaps(res.auxR, comp_mode);
    res.auxG = compress_locmaps(res.auxG, comp_mode);

    // 合成最终带嵌入的 BGR 图
    cv::Mat outBGR;
    {
        cv::Mat chs[3] = { B, G, R }; // 注意 OpenCV 的顺序是 B,G,R
        cv::merge(chs, 3, outBGR);
    }
    res.marked_bgr = outBGR;

    // 评价指标：和原图 bgr (未修改的) 对比
    res.psnr = psnr_u8(bgr, outBGR);
    res.E00_mean = mean_deltaE2000(bgr, outBGR);
    res.payload_used_total = payload.rd; // 已经消耗了多少比特

    return res;
}

// 把 (payload_bits, PSNR_dB) 的曲线点写成 CSV 文件
// img_path 用来生成文件名，比如 lena_color.png -> lena_color_payload_psnr.csv
static bool write_curve_csv(
    const std::string& img_path,
    const std::vector<std::pair<size_t, double>>& curve_points
) {
    fs::path in_path(img_path);

    // 生成输出文件名：<原图stem>_payload_psnr.csv
    // 例如 D:/img/lena_color.png -> lena_color_payload_psnr.csv
    std::string out_name;
    if (in_path.has_stem()) {
        out_name = in_path.stem().string() + "_payload_psnr.csv";
    }
    else {
        out_name = "payload_psnr.csv";
    }

    // 输出路径：当前工作目录下
    fs::path out_dir = fs::current_path();
    fs::path out_path = out_dir / out_name;

    std::ofstream outFile(out_path.string());
    if (!outFile.is_open()) {
        std::cerr << "写CSV失败，无法打开文件: " << out_path << "\n";
        return false;
    }

    outFile << std::fixed << std::setprecision(4);

    // 写表头
    outFile << "payload_bits,PSNR_dB\n";

    // 每一行：载荷(比特), PSNR(分贝)
    for (const auto& pt : curve_points) {
        outFile << pt.first << "," << pt.second << "\n";
    }

    outFile.close();
    std::cout << "CSV 已保存到: " << out_path << "\n";
    return true;
}


//--------------------- 随机bit载荷生成 ---------------------
static std::vector<uint8_t> random_payload_bits(size_t n,
    uint32_t seed = 123) {
    std::vector<uint8_t> v;
    v.reserve(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0, 1);
    for (size_t i = 0; i < n; ++i)
        v.push_back((uint8_t)d(rng));
    return v;
}

//std::vector<uint8_t> random_payload_bits(size_t n) {
//    // 每次调用都用新的随机种子（比如来自硬件熵源）
//    std::random_device rd;
//    std::mt19937_64 rng(rd());  // <-- 不再是固定123456789ULL
//    std::uniform_int_distribution<int> dist(0, 1);
//
//    std::vector<uint8_t> bits;
//    bits.reserve(n);
//    for (size_t i = 0; i < n; ++i) {
//        bits.push_back(static_cast<uint8_t>(dist(rng)));
//    }
//    return bits;
//}



//--------------------- main(): sweep 多载荷 ---------------------
// VS2022 下直接右键“设为启动项”运行即可
int main() {

    // ====== 配置区 ======


    // 输入原图
    std::string inpath = "D:\\Thesis_picture\\coast_cropped.png";

    // 是否把每次嵌入后的图像写到磁盘
    bool save_marked_image = false;

    // 压缩模式: 选一个
    // CompressionMode::ARIC      -> 用算术编码压缩 (Nayuki aric)
    // CompressionMode::ZLIB      -> 用zlib (需要#define USE_ZLIB并正确链接zlib)
    // CompressionMode::ARITH     -> 用轻量级算术编码(推荐：一般比RLE好，又不依赖外部库)
    // CompressionMode::RLE_ONLY  -> 默认只用RLE

    CompressionMode comp_mode = CompressionMode::ARIC;
    // CompressionMode comp_mode = CompressionMode::ZLIB;
    // CompressionMode comp_mode = CompressionMode::ARITH;

    // sweep区间: 从start到end，每次+step
    size_t payload_start = 10000;
    size_t payload_end = 50000;
    size_t payload_step = 1000;


    // ====== 结束配置 ======

    cv::Mat bgr = cv::imread(inpath, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Cannot read image: " << inpath << "\n";
        return 1;
    }
    if (bgr.type() != CV_8UC3) {
        std::cerr << "Expect 8-bit 3-channel color image\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(4);

    // (payload_bits, PSNR_dB) 的采样点，用于画曲线
    std::vector<std::pair<size_t, double>> sweep_results;
    sweep_results.reserve((payload_end - payload_start) / payload_step + 4);

    for (size_t payload_bits = payload_start;
        payload_bits <= payload_end;
        payload_bits += payload_step)
    {
        // 1. 生成随机payload bit流
        BitStream payload;
        payload.push_bits(random_payload_bits(payload_bits));

        // 2. 嵌入
        auto res = embed_brg(bgr, payload, comp_mode);

        // 3. 可选: 保存标记图 & meta
        // 3. 可选: 保存标记图 & meta
        if (save_marked_image) {

            namespace fs = std::filesystem;

            // 取输入图像的文件名主干，比如 "D:/images/lena_color.png" -> "lena_color"
            fs::path in_path(inpath);
            std::string stem = in_path.stem().string();  // 没有扩展名的那部分

            // 我们要把输出都放在当前工作目录
            fs::path out_dir = fs::current_path();

            // 组装带载荷信息的输出文件名
            // 例如: lena_color_marked_30000b.png
            std::string base_name = stem + "_marked_" + std::to_string(payload_bits) + "b";

            fs::path img_out_path = out_dir / (base_name + ".png");
            fs::path meta_out_path = out_dir / (base_name + ".meta.txt");

            // 写入嵌入后的图像
            cv::imwrite(img_out_path.string(), res.marked_bgr);

            // 写meta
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

            std::cout
                << "Saved marked image & meta for payload="
                << payload_bits
                << "\n  -> "
                << img_out_path.string()
                << "\n  -> "
                << meta_out_path.string()
                << "\n";
        }

        // 4. 记录这一点 (载荷请求值, 得到的PSNR)
        sweep_results.push_back({ payload_bits, res.psnr });

        // 5. 打印一行汇总(轻量输出, 不刷爆控制台)
        std::cout << "[payload=" << payload_bits << " bits] "
            << "PSNR=" << res.psnr << " dB, "
            << "ΔE00=" << res.E00_mean << ", "
            << "used_bits=" << res.payload_used_total
            << "\n";
    }

    // 6. 写 CSV 曲线文件 (payload_bits vs PSNR)，文件名自动包含原图stem
    bool ok = write_curve_csv(inpath, sweep_results);
    if (!ok) {
        std::cerr << "警告: CSV写入失败。\n";
    }

    // 7. 控制台上也回显一份，肉眼快速看
    std::cout << "\n=== Curve data (payload_bits  PSNR_dB) ===\n";
    for (auto& pr : sweep_results) {
        std::cout << pr.first << "  " << pr.second << "\n";
    }

    return 0;
}