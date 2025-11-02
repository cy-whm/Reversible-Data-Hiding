// SPDX-License-Identifier: MIT
#pragma once

#include <iostream>
#include <opencv2/opencv.hpp>
#include <random>
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <zlib.h>
#include <fstream>
#include <cmath>
#include <queue>
#include <algorithm>

using namespace std;
using namespace cv;
using MatrixXd = Eigen::MatrixXd;
using VectorXd = Eigen::VectorXd;

class RDH_hou {
public:
    RDH_hou(Mat& img, int L)
        : _L(L), _orig(img.clone()), _img(_orig) {
    }

    inline void reset_img() { _orig.copyTo(_img); }
    inline void reset_bits() { _bits = _bits_master; }
    Mat& get_img() { return _img; }

    // payload bits
    void generate_random_bits();
    int  get_next_bit();
    bool is_empty();
    int  get_bits_size();

    // feature & mask
    vector<Point> detecting_edges();
    vector<Point> identify_corners();
    vector<Point> merge_edges_and_corners(vector<Point>& edge_points, vector<Point>& corner_points);
    Mat generate_mask(vector<Point>& all_feature_points);

    // invariance & helpers
    bool  is_invariant_triplet(const int& row, const int& col);
    int   get_LSB(const int& row, const int& col, const int& channel);
    void  append_to_queue(const vector<int>& LSBs_of_invariance_triplet);
    uchar convert_to_grayscale(const int& row, const int& col);
    vector<uchar> adjacent_pixels(const int& row, const int& col);
    vector<uchar> adjacent_pixels(const int& row, const int& col, const int& aisle);

    // prediction & embedding
    vector<double> calculate_polynomial_coefficients(const vector<uchar>& gray_vec, const vector<uchar>& color_vec);
    uchar  polynomial_value(vector<double> coefficients, const uchar& gray);
    uchar  calculate_predicted_value(const uchar& poly_val, const uchar& gray_i, const uchar& gray_j);
    int    embed_data(const int& row, const int& col, const uchar& predict_val, const int& aisle, const int& bit);
    int    offset_grayscale(const int& r_temp, const int& b_temp, const uchar& gray_v);
    double embedding_distortion(const int& r_temp, const int& g_temp, const int& b_temp, const int& row, const int& col);
    uchar  error_correction_bit(const int& row, const int& col, const uchar& gray_v);

    // ==== New: variance-related utilities for ρ_T ====
    // compute 3x3 local variance on grayscale (exclude borders of width=1)
    cv::Mat local_variance_map() const;
    // build a boolean mask of payload candidates: variance <= rho_T, and not reserved
    cv::Mat build_payload_mask_by_variance(const cv::Mat& var_map,
        double rho_T,
        const vector<Point>& reserved) const;

private:
    int _L = 10000;
    queue<int> _bits_master;
    queue<int> _bits;
    Mat _orig;
    Mat _img;
};

// helpers
vector<unsigned char> serialize_data(const int& N, const int& mc, const vector<int>& tags);
vector<unsigned char> compress_data(const vector<unsigned char>& input, size_t valid_bits);
double compression_ratio(const vector<unsigned char>& serialize_data, const vector<char>& compressed_data);
vector<int> extract_compressed_bits(const vector<unsigned char>& compressed);
