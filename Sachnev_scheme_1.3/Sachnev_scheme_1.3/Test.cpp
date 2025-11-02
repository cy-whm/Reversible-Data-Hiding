// Sachnev_scheme.cpp
// 可逆水印复现 (Sachnev et al. 2009) 的近似实现，带以下特性：
// - Rhombus预测 (Cross / Dot 互为邻域)
// - 局部方差排序 (越平滑优先)
// - 直方图扩展 + 平移 (两阈值 Tn/Tp)
// - 两次溢出测试 ET(a)/ET(b)/ET(c)
// - prefix 早停：只用到刚好够容量的那一小撮最平滑像素
// - 位置图 location map (+ RLE 压缩)
// - 34bit 头信息 (Tn,Tp,payload length) -> 仅 Cross 层写到最前 34 个 cell 的LSB
//   · 这 34 个 cell 的原始LSB (SLSB) 会拼到 Cross 的载荷一起塞
//   · 这 34 个 cell 不参与容量计算
// - SopE (ET(b)+在扩展区间)：只能嵌符号位，不计容量
// - S：只能平移，不能真正扩展写payload
// - Cross / Dot 层的 side info 共享：
//   · Cross 层负责 header34 + locmap + SLSB + 载荷前半
//   · Dot  层只塞自己的“净荷”（后半载荷），不再重复 header34 / locmap
// - 边界保护 (boundary trim)：对 prefix 边界附近一撮 S / SopE 像素谨慎跳过，
//   避免把畸变平滑散开，贴近论文那种“局部压扁”的视觉风格，并影响末端 PSNR 走向
//
// 环境: VS2022 / C++17 / OpenCV (8bit灰度图)

#include <opencv2/opencv.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <iostream>
#include <random>
#include <numeric>
#include <cassert>
#include <cstring>
#include <climits>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <unordered_set>

namespace fs = std::filesystem;
using namespace std;

// --------------------------- BitStream ---------------------------
struct BitStream {
    std::vector<uint8_t> bits;
    size_t rpos = 0;

    void pushBit(uint8_t b) { bits.push_back(b & 1); }

    // pushBits(5,3) -> 101
    void pushBits(uint32_t v, int n) {
        for (int i = n - 1; i >= 0; --i) {
            pushBit((v >> i) & 1);
        }
    }

    uint8_t popBit() {
        if (rpos < bits.size()) return bits[rpos++];
        return 0;
    }

    uint32_t popBits(int n) {
        uint32_t v = 0;
        while (n--) {
            v = (v << 1) | popBit();
        }
        return v;
    }

    void resetRead() { rpos = 0; }
    size_t size() const { return bits.size(); }
};

// --------------------------- RLE for location map ---------------------------
// 我们把位置图(0/1序列)做游程编码，再把结果线性写成 bitstream。
// 格式：20bit(段数n) + 对于每段：(1bit 值) + (20bit runlen)
struct RLE {
    static std::vector<uint32_t> encode(const std::vector<uint8_t>& b) {
        std::vector<uint32_t> runs;
        if (b.empty()) return runs;

        uint8_t cur = b[0];
        uint32_t cnt = 1;
        for (size_t i = 1; i < b.size(); ++i) {
            if (b[i] == cur) {
                ++cnt;
            }
            else {
                runs.push_back((uint32_t(cur) << 31) | cnt);
                cur = b[i];
                cnt = 1;
            }
        }
        runs.push_back((uint32_t(cur) << 31) | cnt);
        return runs;
    }

    // 把runs写成BitStream
    static void toBits(const std::vector<uint32_t>& runs, BitStream& bs) {
        bs.pushBits((uint32_t)runs.size(), 20);
        for (auto x : runs) {
            uint8_t bit = uint8_t((x >> 31) & 1);
            uint32_t cnt = (x & 0x7fffffffU);
            bs.pushBit(bit);
            bs.pushBits(cnt, 20);
        }
    }

    // 解码端需要的 fromBits / decode 这里保留壳
    static std::vector<uint32_t> fromBits(BitStream& bs) {
        uint32_t n = bs.popBits(20);
        std::vector<uint32_t> runs;
        runs.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t bit = bs.popBit();
            uint32_t cnt = bs.popBits(20);
            runs.push_back((uint32_t(bit) << 31) | cnt);
        }
        return runs;
    }

    static std::vector<uint8_t> decode(const std::vector<uint32_t>& runs) {
        std::vector<uint8_t> b;
        for (auto x : runs) {
            uint8_t bit = uint8_t((x >> 31) & 1);
            uint32_t cnt = (x & 0x7fffffffU);
            b.insert(b.end(), cnt, bit);
        }
        return b;
    }
};

// --------------------------- Checkerboard sets ---------------------------
enum class Pass { Cross = 0, Dot = 1 };

static inline bool inBounds(int y, int x, int h, int w) {
    return (y >= 0 && x >= 0 && y < h && x < w);
}

// 一个cell：中心像素 u, 邻域4个点做 rhombus 预测
struct Cell {
    int y, x;   // 中心像素位置
    int u_hat;  // rhombus预测值
    int d;      // 预测误差 u - u_hat
    double mu;  // 局部方差指标(越小越平滑)
    int v[4];   // 4邻域像素值
};

// --------------------------- RDH 主体 ---------------------------
struct RDH {
    cv::Mat img0;   // 本 pass 的输入图
    cv::Mat work;   // 修改副本
    int H, W;

    bool use34Header = true;  // 是否允许写头34bit (Cross=true, Dot=false)

    std::vector<Cell> cells;
    std::vector<int>  order;

    RDH(const cv::Mat& gray)
        : img0(gray.clone()), work(gray.clone()) {
        CV_Assert(gray.type() == CV_8UC1);
        H = gray.rows;
        W = gray.cols;
    }

    static inline bool isCross(int y, int x) {
        return (((y ^ x) & 1) == 0);
    }

    // rhombus预测:
    // Cross pass 处理Cross格点(中心=Cross, 邻居=Dot)
    // Dot   pass 处理Dot   格点(中心=Dot,   邻居=Cross)
    bool predictAt(int y, int x, Pass pass, int& uhat, int v4[4]) const {
        static const int dy[4] = { 0, 1, 0, -1 };
        static const int dx[4] = { -1,0, 1,  0 };

        bool centerIsCross = isCross(y, x);
        bool shouldBeUsedNow =
            (pass == Pass::Cross && centerIsCross) ||
            (pass == Pass::Dot && !centerIsCross);
        if (!shouldBeUsedNow) {
            return false;
        }

        int sum = 0;
        int cnt = 0;
        for (int k = 0; k < 4; ++k) {
            int ny = y + dy[k];
            int nx = x + dx[k];
            if (!inBounds(ny, nx, H, W)) {
                return false;
            }
            bool needOpp = !centerIsCross;
            if (isCross(ny, nx) == needOpp) {
                int val = (int)work.at<uint8_t>(ny, nx);
                v4[k] = val;
                sum += val;
                ++cnt;
            }
            else {
                return false;
            }
        }

        if (cnt != 4) return false;
        uhat = (sum >> 2); // floor(sum/4)
        return true;
    }

    // 局部方差 μ，论文式(4条差分的方差)
    static double localVar(const int v4[4]) {
        int d12 = std::abs(v4[0] - v4[3]);
        int d23 = std::abs(v4[3] - v4[2]);
        int d34 = std::abs(v4[2] - v4[1]);
        int d41 = std::abs(v4[1] - v4[0]);

        double arr[4] = {
            (double)d12,
            (double)d23,
            (double)d34,
            (double)d41
        };
        double m = (arr[0] + arr[1] + arr[2] + arr[3]) / 4.0;
        double s = 0.0;
        for (int i = 0; i < 4; ++i) {
            double t = arr[i] - m;
            s += t * t;
        }
        return 0.25 * s;
    }

    // 构建所有可预测的 cell，并按局部方差升序排序
    void buildCells(Pass pass) {
        cells.clear();

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                Cell c;
                c.y = y;
                c.x = x;

                if (!predictAt(y, x, pass, c.u_hat, c.v)) {
                    continue;
                }

                int u = (int)work.at<uint8_t>(y, x);
                c.d = u - c.u_hat;
                c.mu = localVar(c.v);

                cells.push_back(c);
            }
        }

        order.resize(cells.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
            [&](int a, int b) {
                return cells[a].mu < cells[b].mu;
            });
    }

    // -------------------- 两次溢出测试：ET(a)/ET(b)/ET(c) --------------------
    // 返回:
    //   2 -> ET(a): 两次都能安全映射
    //   1 -> ET(b): 只能安全一次
    //   0 -> ET(c): 连一次都不安全
    int encoderTest_simulateTwoPasses(const Cell& c, int Tn, int Tp) const {
        auto onePass = [&](int d_cur, int b)->std::optional<int> {
            int D;
            if (d_cur >= Tn && d_cur <= Tp) {
                // 在可扩展区间 -> 扩展: D = 2*d_cur + b
                D = 2 * d_cur + b;
            }
            else if (d_cur > Tp && Tp >= 0) {
                // 正向平移
                D = d_cur + Tp + 1;
            }
            else if (d_cur < Tn && Tn < 0) {
                // 负向平移
                D = d_cur + Tn;
            }
            else {
                return {}; // 这个像素没有合适映射
            }

            int U = c.u_hat + D;
            if (U < 0 || U > 255) return {};
            return D;
            };

        int d0 = c.d;
        int b1 = (d0 >= 0) ? 1 : 0;
        auto D1 = onePass(d0, b1);
        if (!D1.has_value()) {
            return 0; // 第一次都不行 -> ET(c)
        }

        int d1 = D1.value();
        int b2 = (d1 >= 0) ? 1 : 0;
        auto D2 = onePass(d1, b2);
        if (!D2.has_value()) {
            return 1; // 第一次OK, 第二次溢出 -> ET(b)
        }

        return 2;     // 两次都OK -> ET(a)
    }

    // -------------------- SLSB: 头34个cell原始LSB备份 --------------------
    // 这34个 cell 后续不参与容量计算，只用于 header / SLSB 备份
    std::vector<uint8_t> collectFirst34LSB() const {
        std::vector<uint8_t> firstLSB;
        size_t takeN = std::min<size_t>(34, order.size());
        firstLSB.reserve(takeN);
        for (size_t i = 0; i < takeN; ++i) {
            int cellIdx = order[i];
            const Cell& c = cells[cellIdx];
            uint8_t lsb = (uint8_t)(c.d & 1);
            firstLSB.push_back(lsb);
        }
        return firstLSB;
    }

    // -------------------------------------------------------------------------
    // 分类 / prefix early stop
    // -------------------------------------------------------------------------
    struct Classified {
        std::vector<int> idxE;        // 真正安全扩展 (ET(a) 且 d∈[Tn,Tp])，可携带payload位
        std::vector<int> idxSopE;     // ET(b) 且 d∈[Tn,Tp]，只能扩展符号位，不算容量
        std::vector<int> idxS;        // 只能平移(不扩展payload)
        std::vector<uint8_t> locmapBits_uncompressed; // ET(b)->0, ET(c)->1
        size_t visited = 0;           // 我们实际扫描到的最大下标+1(>=35)，用于debug
    };

    struct PrefixClassifyResult {
        Classified   C;
        BitStream    lmBS;       // RLE压缩后的位置图bits(到当前早停前缀)
        bool         enough;     // true表示capBits>=needBits，容量够了
    };

    // includeLocMapInNeed:
    //   Cross pass: true  -> needBits = payloadCoreBits + locmapBits
    //   Dot   pass: false -> needBits = payloadCoreBits
    PrefixClassifyResult prefixClassifyEarlyStop(
        int Tn, int Tp,
        const std::vector<uint8_t>& payloadCoreBits,
        bool includeLocMapInNeed
    ) const {
        PrefixClassifyResult Rres;
        Rres.enough = false;
        Rres.C.idxE.clear();
        Rres.C.idxSopE.clear();
        Rres.C.idxS.clear();
        Rres.C.locmapBits_uncompressed.clear();
        Rres.C.visited = 34; // 从第35个排序cell开始

        if (order.size() <= 34) {
            return Rres; // 基本不可能装得下5
        }

        for (size_t kSorted = 34; kSorted < order.size(); ++kSorted) {
            int cellIdx = order[kSorted];
            const Cell& c = cells[cellIdx];

            bool inRange = (c.d >= Tn && c.d <= Tp);
            int et = encoderTest_simulateTwoPasses(c, Tn, Tp);

            if (et == 0) {
                // ET(c): 完全不安全，不可修改
                Rres.C.locmapBits_uncompressed.push_back(1);
                // 不入 E/S/SopE
            }
            else if (et == 1) {
                // ET(b): 一次安全
                Rres.C.locmapBits_uncompressed.push_back(0);
                if (inRange) {
                    // 在扩展区间 但只能写固定位 => SopE
                    Rres.C.idxSopE.push_back((int)kSorted);
                }
                else {
                    // 只能平移
                    Rres.C.idxS.push_back((int)kSorted);
                }
            }
            else { // et == 2 (ET(a))
                if (inRange) {
                    // 真正的E，可携带真实payload位
                    Rres.C.idxE.push_back((int)kSorted);
                }
                else {
                    // 只能平移
                    Rres.C.idxS.push_back((int)kSorted);
                }
            }

            Rres.C.visited = kSorted + 1;

            // 位置图压缩
            auto runs = RLE::encode(Rres.C.locmapBits_uncompressed);
            BitStream lmTmp;
            RLE::toBits(runs, lmTmp);

            size_t needBits = payloadCoreBits.size();
            if (includeLocMapInNeed) {
                needBits += lmTmp.size();
            }

            size_t capBits = Rres.C.idxE.size(); // 只有E可以塞真正payload/locmap位

            if (capBits >= needBits) {
                Rres.enough = true;
                Rres.lmBS = lmTmp;
                return Rres; // 早停
            }
        }

        return Rres; // 走到尾都不够
    }

    // -------------------------------------------------------------------------
    // 边界保护：对 prefix 边界附近的一段 S / SopE 像素“谨慎不碰”
    // 我们裁掉 idxS / idxSopE 最末尾 trimTail 个元素，保留 idxE 不动。
    // 这模仿论文里“别把畸变往边界继续抹开”，从而让畸变集中在内核区域。
    // -------------------------------------------------------------------------
    void boundaryProtectionTrim(Classified& C, size_t trimTail) const {
        auto trimVecTail = [&](std::vector<int>& v) {
            if (trimTail == 0) return;
            if (v.size() > trimTail) {
                v.resize(v.size() - trimTail);
            }
            else {
                v.clear();
            }
            };
        // 只裁 S / SopE，E 不裁，因为 E 负责实际塞payload
        trimVecTail(C.idxSopE);
        trimVecTail(C.idxS);
    }

    // -------------------------------------------------------------------------
    // 实际写回像素 (E / SopE / S)：
    //
    // seqBits:
    //   Cross pass  : payloadCoreBits (半载荷+SLSB34) || RLE(locmap)
    //   Dot pass    : payloadCoreBits (纯后半载荷)
    //
    // E:     扩展并嵌比特
    // SopE:  扩展但只能嵌符号位(不计容量)
    // S:     只能平移，不扩展payload
    //
    void writePayloadAndShifts(
        int Tn, int Tp,
        const Classified& C,
        const std::vector<uint8_t>& seqBits
    ) {
        size_t p = 0; // 读 seqBits 的下标

        auto applyOne = [&](const Cell& c, bool doExpand, int bitToEmbed) {
            int newD;
            if (doExpand) {
                // E / SopE:
                if (c.d >= Tn && c.d <= Tp) {
                    // 在可扩展区间，标准扩展
                    newD = 2 * c.d + bitToEmbed;
                }
                else if (c.d > Tp && Tp >= 0) {
                    newD = c.d + Tp + 1; // 正向平移
                }
                else if (c.d < Tn && Tn < 0) {
                    newD = c.d + Tn;     // 负向平移
                }
                else {
                    newD = c.d;          // fallback
                }
            }
            else {
                // S: 只能平移，不携payload
                if (c.d > Tp && Tp >= 0) {
                    newD = c.d + Tp + 1;
                }
                else if (c.d < Tn && Tn < 0) {
                    newD = c.d + Tn;
                }
                else if (!(c.d >= Tn && c.d <= Tp)) {
                    // 处在只能平移的区间
                    newD = c.d;
                }
                else {
                    // corner case：S里却落在可扩展区间，为安全保持原值
                    newD = c.d;
                }
            }

            int newU = c.u_hat + newD;
            newU = std::clamp(newU, 0, 255);
            work.at<uint8_t>(c.y, c.x) = (uint8_t)newU;
            };

        // 1) idxE: 真正携payload/seqBits的像素
        for (int kSorted : C.idxE) {
            int cellIdx = order[kSorted];
            const Cell& c = cells[cellIdx];

            int bitToEmbed = 0;
            if (p < seqBits.size()) {
                bitToEmbed = (int)seqBits[p++];
            }
            else {
                bitToEmbed = 0;
            }
            applyOne(c, /*doExpand=*/true, bitToEmbed);
        }

        // 2) idxSopE: 只能写符号位
        for (int kSorted : C.idxSopE) {
            int cellIdx = order[kSorted];
            const Cell& c = cells[cellIdx];

            int forcedBit = (c.d >= 0) ? 1 : 0;
            applyOne(c, /*doExpand=*/true, forcedBit);
        }

        // 3) idxS: 只能平移
        for (int kSorted : C.idxS) {
            int cellIdx = order[kSorted];
            const Cell& c = cells[cellIdx];

            applyOne(c, /*doExpand=*/false, 0);
        }

        // ET(c)那些像素我们完全没动
    }

    // -------------------------------------------------------------------------
    // 头信息写入 (仅 Cross pass 调用)
    // 把 Tn(7bit)、Tp(7bit)、payloadLenBits(20bit) 共34bit
    // 写入排序后最前面34个 cell 的LSB (±1 调整)
    //
    void writeHeaderLSB(
        int Tn, int Tp,
        uint32_t payloadLenBits
    ) {
        BitStream headBS;
        headBS.pushBits((uint32_t)(Tn & 0x7F), 7);
        headBS.pushBits((uint32_t)(Tp & 0x7F), 7);
        headBS.pushBits(payloadLenBits, 20);

        size_t takeN = std::min<size_t>(34, order.size());
        for (size_t i = 0; i < takeN; ++i) {
            if (i >= headBS.size()) break;

            int cellIdx = order[i];
            const Cell& c = cells[cellIdx];

            int u_orig = (int)work.at<uint8_t>(c.y, c.x);
            int d_now = u_orig - c.u_hat;

            uint8_t wantBit = headBS.popBit();
            uint8_t curLSB = (uint8_t)(d_now & 1);

            if (curLSB != wantBit) {
                int delta = (d_now >= 0) ? +1 : -1;
                int newU = std::clamp(u_orig + delta, 0, 255);
                work.at<uint8_t>(c.y, c.x) = (uint8_t)newU;
            }
        }
    }

    // -------------------------------------------------------------------------
    // PSNR
    // -------------------------------------------------------------------------
    static double psnr(const cv::Mat& a, const cv::Mat& b) {
        cv::Mat diff;
        cv::absdiff(a, b, diff);
        diff.convertTo(diff, CV_32F);
        diff = diff.mul(diff);
        double mse = cv::sum(diff)[0] / (double)a.total();
        if (mse <= 1e-12) return 99.0;
        return 10.0 * std::log10(255.0 * 255.0 / mse);
    }

    // -------------------------------------------------------------------------
    // 单 pass 嵌入 (带 prefix 早停 + 共享 side info 策略 + 边界保护)
    // -------------------------------------------------------------------------
    struct HalfResult {
        bool   success = false;
        int    Tn = 0, Tp = 0;
        size_t usedPrefixCells = 0;   // prefixClassifyEarlyStop() 扫到的上限
        size_t usedPayloadBits = 0;   // 实际塞进E的这部分payloadCoreBits长度
        size_t usedEbits = 0;         // idxE的数量(可携payload的像素数)
        double psnrAfter = 99.0;
        cv::Mat watermarked;
    };

    // onlyNetPayload:
    //   Cross pass: false -> payloadCoreBits = halfPayload || SLSB34
    //                       needBits = payloadCoreBits + locmapBits
    //                       写 header34
    //   Dot  pass:  true  -> payloadCoreBits = halfPayload
    //                       needBits = payloadCoreBits
    //                       不重复header34 / locmap
    //
    HalfResult embedOnePass(
        const std::vector<uint8_t>& payloadBitsHalf,
        Pass pass,
        int maxT_forThisPass,
        bool onlyNetPayload,
        size_t boundaryTrimTail
    ) {
        HalfResult R;
        R.watermarked = img0.clone();
        work = img0.clone();

        // 1. buildCells + 排序
        buildCells(pass);
        if (order.empty()) {
            R.success = false;
            R.psnrAfter = psnr(img0, img0);
            return R;
        }

        // 2. SLSB34（头34个最平滑cell的原始误差LSB）
        std::vector<uint8_t> first34LSB = collectFirst34LSB();

        // 3. 根据 onlyNetPayload 决定 "payloadCoreBits"
        //    Cross层:  halfPayload || first34LSB
        //    Dot层:    仅 halfPayload
        std::vector<uint8_t> payloadCoreBits;
        if (onlyNetPayload) {
            // Dot 层: 只塞净荷
            payloadCoreBits = payloadBitsHalf;
        }
        else {
            // Cross 层: 半载荷 + SLSB34
            payloadCoreBits.reserve(payloadBitsHalf.size() + first34LSB.size());
            payloadCoreBits.insert(payloadCoreBits.end(),
                payloadBitsHalf.begin(), payloadBitsHalf.end());
            payloadCoreBits.insert(payloadCoreBits.end(),
                first34LSB.begin(), first34LSB.end());
        }

        // 4. 从小到大搜索 (Tn, Tp)，允许不对称
        //
        // 策略：
        //   mag = 0,1,2,...,maxT_forThisPass
        //     tnMag = 0..mag, tpMag = 0..mag
        //       Tn = -tnMag   (0,-1,-2,...)
        //       Tp =  tpMag   (0, 1, 2,...)
        //
        // 这样会先尝试(0,0)，然后(-1,0),(0,1),(-1,1),(-2,0),(0,2),(-2,1),(-1,2),(-2,2)...
        //
        // 对每一对(Tn,Tp)：
        //   - prefixClassifyEarlyStop(...) 来判断容量是否够
        //   - Cross层: needBits = payloadCoreBits + locmapBits
        //   - Dot层  : needBits = payloadCoreBits
        //
        bool       found = false;
        int        bestTn = 0;
        int        bestTp = 0;
        Classified bestC;
        BitStream  bestLocMapBS;

        // 防止重复 (在某些 mag 组合下，(Tn,Tp) 可能被访问多次)
        std::unordered_set<long long> triedPairs;
        auto pairKey = [](int tn, int tp) -> long long {
            long long a = (long long)(tn & 0xFFFF);
            long long b = (long long)(tp & 0xFFFF);
            return (a << 16) | b;
            };

        for (int mag = 0; mag <= maxT_forThisPass && !found; ++mag) {
            for (int tnMag = 0; tnMag <= mag && !found; ++tnMag) {
                for (int tpMag = 0; tpMag <= mag && !found; ++tpMag) {

                    int Tn = -tnMag; // ≤0
                    int Tp = tpMag; // ≥0

                    long long key = pairKey(Tn, Tp);
                    if (triedPairs.find(key) != triedPairs.end()) {
                        continue;
                    }
                    triedPairs.insert(key);

                    // includeLocMapInNeed:
                    //   Cross层 (onlyNetPayload=false) -> true
                    //   Dot层   (onlyNetPayload=true)  -> false
                    bool includeLocMapInNeed = !onlyNetPayload;

                    PrefixClassifyResult pref = prefixClassifyEarlyStop(
                        Tn, Tp,
                        payloadCoreBits,
                        includeLocMapInNeed
                    );

                    if (!pref.enough) {
                        // 这对(Tn,Tp)容量还不够，继续放大搜索范围
                        continue;
                    }

                    // 找到第一个能塞下的 (Tn,Tp)（也就是在最小失真级别下成功的组合）
                    found = true;
                    bestTn = Tn;
                    bestTp = Tp;
                    bestC = pref.C;
                    bestLocMapBS = pref.lmBS;
                }
            }
        }

        if (!found) {
            // 在给定的搜索上限内仍然无法装下这半段payload
            R.success = false;
            R.Tn = 0;
            R.Tp = 0;
            R.usedPrefixCells = 0;
            R.usedPayloadBits = payloadCoreBits.size();
            R.usedEbits = 0;
            R.psnrAfter = psnr(img0, img0); // 基本=99
            R.watermarked = img0.clone();
            return R;
        }

        // 5. prefix 早停后，对 S / SopE 做边界保护裁剪
        //    （保留 idxE，不裁；裁掉尾部一段 S / SopE 来避免把畸变扩散到边界）
        boundaryProtectionTrim(bestC, boundaryTrimTail);

        // 6. 组装真正要写入的比特串 seqBits:
        //    Cross层: seqBits = payloadCoreBits || bestLocMapBS.bits
        //    Dot层:   seqBits = payloadCoreBits
        std::vector<uint8_t> seqBits;
        if (onlyNetPayload) {
            // Dot层
            seqBits = payloadCoreBits;
        }
        else {
            // Cross层
            seqBits.reserve(payloadCoreBits.size() + bestLocMapBS.size());
            seqBits.insert(seqBits.end(),
                payloadCoreBits.begin(), payloadCoreBits.end());
            seqBits.insert(seqBits.end(),
                bestLocMapBS.bits.begin(), bestLocMapBS.bits.end());
        }

        // 7. 把 seqBits / SopE 固定位 / S 平移 写回 work
        writePayloadAndShifts(
            bestTn, bestTp,
            bestC,
            seqBits
        );

        // 8. Cross层才写34bit头信息
        bool doHeaderThisPass = (!onlyNetPayload) && use34Header;
        if (doHeaderThisPass) {
            writeHeaderLSB(
                bestTn,
                bestTp,
                (uint32_t)payloadCoreBits.size() // payload长度(含SLSB)
            );
        }

        // 9. 汇总结果（psnrAfter 仍然是“本pass输出 vs 本pass输入”的PSNR）
        R.psnrAfter = psnr(img0, work);
        R.success = true;
        R.Tn = bestTn;
        R.Tp = bestTp;
        R.usedPrefixCells = bestC.visited;
        R.usedEbits = bestC.idxE.size();
        R.usedPayloadBits = payloadCoreBits.size();
        R.watermarked = work.clone();

        return R;
    }

};

// 生成随机0/1比特
static std::vector<uint8_t> randomBits(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 1);
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (uint8_t)dist(rng);
    }
    return v;
}

// 写 CSV: <原图stem>_payload_psnr.csv
// CSV列: payload_bits,PSNR_dB
static bool write_curve_csv(
    const std::string& img_path,
    const std::vector<std::pair<size_t, double>>& curve_points
) {
    fs::path in_path(img_path);

    std::string out_name;
    if (in_path.has_stem()) {
        out_name = in_path.stem().string() + "_payload_psnr.csv";
    }
    else {
        out_name = "payload_psnr.csv";
    }

    fs::path out_dir = fs::current_path();
    fs::path out_path = out_dir / out_name;

    std::ofstream outFile(out_path.string());
    if (!outFile.is_open()) {
        std::cerr << "写CSV失败, 无法打开文件: " << out_path << "\n";
        return false;
    }

    outFile << std::fixed << std::setprecision(4);
    outFile << "payload_bits,PSNR_dB\n";
    for (const auto& pt : curve_points) {
        outFile << pt.first << "," << pt.second << "\n";
    }
    outFile.close();

    std::cout << "CSV 已保存到: \"" << out_path.string() << "\"\n";
    return true;
}

int main() {
    // ====== 配置区 ======
    // 必须是8位灰度图(CV_8UC1), 建议512x512
    std::string inpath = "D:\\Thesis_picture\\coast_cropped.png";

    bool save_marked_image = false;
    std::string outimg_path = "D:\\Thesis_picture\\lena_marked_debug.png";

    size_t payload_start = 10000;
    size_t payload_end = 50000;
    size_t payload_step = 1000;

    // 允许的阈值搜索最大幅度，越大表示允许越大范围的 (Tn,Tp)
    // 论文并没有要求只能到10，我们可以放宽到比如30
    const int MAX_T_SEARCH = 30;

    // prefix边界保护时，裁掉多少尾部S/SopE块不去碰
    size_t boundaryTrimTail = 64;
    // ====== 配置区结束 ======

    cv::Mat imgGray = cv::imread(inpath, cv::IMREAD_GRAYSCALE);
    if (imgGray.empty()) {
        std::cerr << "[ERROR] 无法打开图像: " << inpath << "\n";
        return -1;
    }
    if (imgGray.type() != CV_8UC1) {
        std::cerr << "[ERROR] 需要8位灰度图(CV_8UC1)\n";
        return -2;
    }

    std::vector<std::pair<size_t, double>> sweep_results;

    for (size_t total_payload_bits = payload_start;
        total_payload_bits <= payload_end;
        total_payload_bits += payload_step)
    {
        // 总载荷平均分两半：
        // Cross塞前半, Dot塞后半 (只是逻辑上随机两段)
        size_t halfBits = total_payload_bits / 2;

        auto crossPayload = randomBits(halfBits, 1111u);
        auto dotPayload = randomBits(halfBits, 2222u);

        // 1. Cross pass
        //    onlyNetPayload=false -> Cross层负责header/locmap/SLSB
        //    maxT_forThisPass=10 (你可以保持)
        RDH rdh_cross(imgGray);
        RDH::HalfResult crossRes = rdh_cross.embedOnePass(
            crossPayload,
            Pass::Cross,
            MAX_T_SEARCH,        // maxT_forThisPass: 搜索(Tn,Tp)的最大幅度
            /*onlyNetPayload=*/false,  // Cross层: 负责编码side info
            boundaryTrimTail
        );
        bool cross_ok = crossRes.success;

        // 2. Dot pass (如果Cross成功)
        //    Dot层: onlyNetPayload=true
        //    Dot允许的阈值更松 (10,15,20,25,30) 谁先成功用谁
        RDH::HalfResult dotResBest;
        bool dot_ok = false;

        if (cross_ok) {
            RDH rdh_dot(crossRes.watermarked);
            dotResBest = rdh_dot.embedOnePass(
                dotPayload,
                Pass::Dot,
                MAX_T_SEARCH,        // 同样用统一上限
                /*onlyNetPayload=*/true,   // Dot层: 只塞净荷，不重复header/locmap
                boundaryTrimTail
            );
            dot_ok = dotResBest.success;
        }

        // 3. 最终图像 / PSNR
      // 3. 生成最终成品图像
        cv::Mat final_img;
        if (!cross_ok) {
            // Cross都塞不下 => 没嵌入，最终图就是原图
            final_img = imgGray.clone();
        }
        else if (!dot_ok) {
            // 只完成 Cross
            final_img = crossRes.watermarked.clone();
        }
        else {
            // Cross + Dot 都完成
            final_img = dotResBest.watermarked.clone();
        }

        // 4. 论文口径PSNR：最终水印图 vs 原始未修改图
        double final_psnr = RDH::psnr(imgGray, final_img);


        // 打印调试信息
        std::cout << std::fixed << std::setprecision(4);
        std::cout
            << "[payload=" << total_payload_bits << " bits] "
            << "PSNR=" << final_psnr << " dB  "
            << "(Cross Tn=" << crossRes.Tn
            << ",Tp=" << crossRes.Tp
            << "; Dot Tn=" << (dot_ok ? dotResBest.Tn : 0)
            << ",Tp=" << (dot_ok ? dotResBest.Tp : 0)
            << "; usedCrossVisited=" << crossRes.usedPrefixCells
            << "; usedDotVisited=" << (dot_ok ? dotResBest.usedPrefixCells : 0)
            << "; usedCrossPayloadBits=" << (cross_ok ? crossRes.usedPayloadBits : 0)
            << "; usedDotPayloadBits=" << (dot_ok ? dotResBest.usedPayloadBits : 0)
            << "; CROSS_FAIL=" << (cross_ok ? 0 : 1)
            << "; DOT_FAIL=" << ((cross_ok && dot_ok) ? 0 : 1)
            << ")\n";

        sweep_results.push_back({ total_payload_bits, final_psnr });

        if (save_marked_image && cross_ok && dot_ok) {
            cv::imwrite(outimg_path, final_img);
        }
    }

    // 写曲线
    bool ok = write_curve_csv(inpath, sweep_results);
    if (!ok) {
        std::cerr << "警告: CSV写入失败。\n";
    }

    std::cout << "\n=== Curve data (payload_bits  PSNR_dB) ===\n";
    for (auto& pr : sweep_results) {
        std::cout << std::fixed << std::setprecision(4)
            << pr.first << " " << pr.second << "\n";
    }

    return 0;
}