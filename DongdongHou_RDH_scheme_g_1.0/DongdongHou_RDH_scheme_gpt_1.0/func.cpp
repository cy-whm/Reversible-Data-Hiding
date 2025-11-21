// SPDX-License-Identifier: MIT
#include "DongdongHou_scheme_gpt_v1.0.h"

#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <sstream>
#include <set>

using std::vector;

static vector<unsigned char> unpackBitsLSB(const vector<unsigned char>& bytes, size_t valid_bits) {
    vector<unsigned char> bits;
    bits.reserve(valid_bits);
    size_t produced = 0;
    for (unsigned char byte : bytes) {
        for (int bitpos = 0; bitpos < 8 && produced < valid_bits; ++bitpos) {
            bits.push_back((byte >> bitpos) & 0x01u);
            ++produced;
        }
        if (produced >= valid_bits) break;
    }
    return bits;
}

void RDH_hou::generate_random_bits() {
    std::mt19937 gen{ std::random_device{}() };
    std::bernoulli_distribution dist(0.5);
    std::queue<int> empty; std::swap(_bits_master, empty);
    for (int i = 0; i < _L; ++i) _bits_master.push(dist(gen) ? 1 : 0);
    reset_bits();
}

int RDH_hou::get_next_bit() {
    if (_bits.empty()) return -1;
    int b = _bits.front(); _bits.pop(); return b;
}
bool RDH_hou::is_empty() { return _bits.empty(); }
int  RDH_hou::get_bits_size() { return (int)_bits.size(); }

vector<Point> RDH_hou::detecting_edges() {
    double low_threshold = 50, high_threshold = 150;
    Mat gray; cvtColor(_img, gray, COLOR_BGR2GRAY);
    Mat edges; Canny(gray, edges, low_threshold, high_threshold);
    vector<Point> pts;
    for (int y = 0; y < edges.rows; ++y)
        for (int x = 0; x < edges.cols; ++x)
            if (edges.at<uchar>(y, x) == 255) pts.push_back(Point(x, y));
    return pts;
}

vector<Point> RDH_hou::identify_corners() {
    vector<Point2f> corners; int max_corners = 100; double quality_level = 0.01, min_distance = 10;
    Mat gray; cvtColor(_img, gray, COLOR_BGR2GRAY);
    goodFeaturesToTrack(gray, corners, max_corners, quality_level, min_distance);
    vector<Point> pts; pts.reserve(corners.size());
    for (auto& c : corners) pts.push_back(Point(c));
    return pts;
}

vector<Point> RDH_hou::merge_edges_and_corners(vector<Point>& edge_points, vector<Point>& corner_points) {
    vector<Point> all; all.reserve(edge_points.size() + corner_points.size());
    all.insert(all.end(), edge_points.begin(), edge_points.end());
    all.insert(all.begin(), corner_points.begin(), corner_points.end());
    std::sort(all.begin(), all.end(), [](const Point& a, const Point& b) { return (a.y == b.y) ? (a.x < b.x) : (a.y < b.y); });
    auto last = std::unique(all.begin(), all.end(), [](const Point& a, const Point& b) { return a.x == b.x && a.y == b.y; });
    all.erase(last, all.end());
    return all;
}

Mat RDH_hou::generate_mask(vector<Point>& pts) {
    Mat m = Mat::zeros(_img.size(), CV_8UC1);
    for (auto& p : pts) m.at<uchar>(p) = 255;
    return m;
}

bool RDH_hou::is_invariant_triplet(const int& row, const int& col) {
    const Vec3b& px = _img.at<Vec3b>(row, col);
    double b = px[0], g = px[1], r = px[2];
    uchar gray_v1 = (uchar)round(0.114 * (2 * floor(b / 2)) + 0.587 * g + 0.299 * r);
    uchar gray_v2 = (uchar)round(0.114 * (2 * floor(b / 2) + 1) + 0.587 * g + 0.299 * r);
    return gray_v1 == gray_v2;
}

int RDH_hou::get_LSB(const int& row, const int& col, const int& channel) {
    if (channel < 0 || channel > 2) return -1;
    return _img.at<Vec3b>(row, col)[channel] & 1;
}
void RDH_hou::append_to_queue(const vector<int>& v) { for (int x : v) _bits.push(x); }

uchar RDH_hou::convert_to_grayscale(const int& row, const int& col) {
    const Vec3b& p = _img.at<Vec3b>(row, col);
    return (uchar)round(0.114 * p[0] + 0.587 * p[1] + 0.299 * p[2]);
}

vector<uchar> RDH_hou::adjacent_pixels(const int& row, const int& col) {
    vector<uchar> t; t.reserve(3);
    for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) if (i + j) t.push_back(convert_to_grayscale(row + i, col + j));
    return t;
}
vector<uchar> RDH_hou::adjacent_pixels(const int& row, const int& col, const int& aisle) {
    vector<uchar> t; t.reserve(3);
    for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) if (i + j > 0) t.push_back(_img.at<Vec3b>(row + i, col + j)[aisle]);
    return t;
}

vector<double> RDH_hou::calculate_polynomial_coefficients(const vector<uchar>& g, const vector<uchar>& c) {
    int n = (int)g.size();
    double sum = 0.0, sq = 0.0; for (uchar v : c) { double d = v; sum += d; sq += d * d; }
    double mean = sum / n, var = (sq / n) - (mean * mean);
    const double T = 1e-5;
    if (var < T) { vector<double> co(n, 0.0); co[0] = mean; return co; }
    MatrixXd V(n, n);
    for (int i = 0; i < n; ++i) { double base = g[i]; for (int j = 0; j < n; ++j) V(i, j) = pow(base, j); }
    vector<double> cd(c.begin(), c.end());
    Eigen::Map<VectorXd> y(cd.data(), cd.size());
    MatrixXd Vt = V.transpose(); MatrixXd VtV = Vt * V; VectorXd Vty = Vt * y;
    Eigen::JacobiSVD<MatrixXd> svd(VtV, Eigen::ComputeThinU | Eigen::ComputeThinV);
    VectorXd coef = svd.solve(Vty);
    return vector<double>(coef.data(), coef.data() + coef.size());
}

uchar RDH_hou::polynomial_value(vector<double> co, const uchar& gray) {
    vector<double> g(co.size());
    for (size_t i = 0; i < co.size(); ++i) g[i] = pow((double)gray, (int)i);
    Eigen::Map<VectorXd> gv(g.data(), g.size());
    Eigen::Map<VectorXd> cv(co.data(), co.size());
    double p = round(cv.dot(gv));
    if (p < 0) p = 0; if (p > 255) p = 255; return (uchar)p;
}

uchar RDH_hou::calculate_predicted_value(const uchar& pv, const uchar& gi, const uchar& gj) {
    if (pv < std::min(gi, gj)) return std::min(gi, gj);
    if (pv > std::max(gi, gj)) return std::max(gi, gj);
    return pv;
}

int RDH_hou::embed_data(const int& row, const int& col, const uchar& pred, const int& ch, const int& bit) {
    int err = (int)_img.at<Vec3b>(row, col)[ch] - pred;
    return (int)pred + err * 2 + bit;
}

int RDH_hou::offset_grayscale(const int& r2, const int& b2, const uchar& gray) {
    return (int)round((gray - 0.299 * (double)r2 - 0.114 * (double)b2) / 0.587);
}

double RDH_hou::embedding_distortion(const int& r2, const int& g2, const int& b2, const int& row, const int& col) {
    const Vec3b& p = _img.at<Vec3b>(row, col);
    double dr = (double)p[2] - r2;
    double dg = (double)p[1] - g2;
    double db = (double)p[0] - b2;
    return sqrt(dr * dr + dg * dg + db * db);
}

uchar RDH_hou::error_correction_bit(const int& row, const int& col, const uchar& gray) {
    const Vec3b& p = _img.at<Vec3b>(row, col);
    double r = p[2], b = p[0];
    int fg = (int)round((gray - 0.299 * r - 0.114 * b) / 0.587);
    int err = abs((int)p[1] - fg);
    return (uchar)(err & 1);
}

// ====== New: variance map and payload mask ======
cv::Mat RDH_hou::local_variance_map() const {
    // 灰度 → 32F
    cv::Mat gray8;
    cv::cvtColor(_img, gray8, cv::COLOR_BGR2GRAY);
    cv::Mat gray;
    gray8.convertTo(gray, CV_32F);           // 0..255 的 float

    // E[X]（3x3 均值）
    cv::Mat mean;
    cv::boxFilter(gray, mean, CV_32F, cv::Size(3, 3),
        cv::Point(-1, -1), /*normalize=*/true, cv::BORDER_REPLICATE);

    // E[X^2]
    cv::Mat sqr, mean2;
    cv::multiply(gray, gray, sqr);           // X^2, CV_32F
    cv::boxFilter(sqr, mean2, CV_32F, cv::Size(3, 3),
        cv::Point(-1, -1), /*normalize=*/true, cv::BORDER_REPLICATE);

    // Var = E[X^2] - (E[X])^2  （全是 CV_32F，类型对齐，稳定）
    cv::Mat var = mean2 - mean.mul(mean);
    return var; // CV_32F
}


cv::Mat RDH_hou::build_payload_mask_by_variance(const cv::Mat& var_map,
    double rho_T,
    const vector<Point>& reserved) const {
    Mat mask = Mat::zeros(_img.size(), CV_8UC1);
    // allow scanning区域：不包括图像最外一圈（因为用到 2x2 邻域）
    for (int y = 0; y < var_map.rows - 1; ++y) {
        for (int x = 0; x < var_map.cols - 1; ++x) {
            float v = var_map.at<float>(y, x);
            if (v <= (float)rho_T) mask.at<uchar>(y, x) = 255;
        }
    }
    for (auto& p : reserved) if (0 <= p.y && p.y < mask.rows && 0 <= p.x && p.x < mask.cols)
        mask.at<uchar>(p) = 0;
    return mask;
}

// ---- serialization / compression ----
vector<unsigned char> serialize_data(const int& N, const int& mc, const vector<int>& tags) {
    vector<unsigned char> seq; seq.resize(sizeof(N));
    std::memcpy(seq.data(), &N, sizeof(N));
    seq.push_back(0);
    unsigned char cur = 0; int bc = 0;
    cur |= (mc & 0x01); bc = 1;
    for (int t : tags) {
        cur |= (t & 0x01) << bc; ++bc;
        if (bc == 8) { seq.back() = cur; seq.push_back(0); cur = 0; bc = 0; }
    }
    if (bc > 0) seq.back() = cur;
    return seq;
}

vector<unsigned char> compress_data(const vector<unsigned char>& input, size_t valid_bits) {
    if (valid_bits == 0) return {};
    if (valid_bits > input.size() * 8ULL) throw std::invalid_argument("compression(): valid_bits exceeds input bit length");
    vector<unsigned char> bits = unpackBitsLSB(input, valid_bits);
    std::ostringstream oss(std::ios::binary); BitOutputStream bout(oss);
    ArithmeticEncoder enc(32, bout);
    std::vector<std::uint32_t> init = { 1u,1u }; SimpleFrequencyTable freqs(init);
    auto renorm = [&]() {
        const std::uint32_t TH = (1u << 15);
        if (freqs.getTotal() >= TH) {
            for (int s = 0; s < 2; ++s) { std::uint32_t f = freqs.get(s), nf = (f >> 1); if (nf == 0) nf = 1; freqs.set(s, nf); }
        }
        };
    for (unsigned char b : bits) { enc.write(freqs, (int)b); freqs.increment((int)b); renorm(); }
    enc.finish(); bout.finish();
    const std::string payload = oss.str();
    return vector<unsigned char>(payload.begin(), payload.end());
}

double compression_ratio(const vector<unsigned char>& ser, const vector<char>& cmp) {
    return ser.size() > 0 ? (1.0 - (double)cmp.size() / ser.size()) * 100.0 : 0.0;
}

vector<int> extract_compressed_bits(const vector<unsigned char>& compressed) {
    vector<int> out; out.reserve(compressed.size() * 8);
    for (unsigned char B : compressed)
        for (int bitpos = 0; bitpos < 8; ++bitpos)
            out.push_back((B >> bitpos) & 1);
    return out;
}
