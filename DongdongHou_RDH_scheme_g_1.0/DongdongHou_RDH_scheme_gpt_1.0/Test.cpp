// SPDX-License-Identifier: MIT
#include "DongdongHou_scheme_gpt_v1.0.h"
#include <iostream>
#include <fstream>
#include <iomanip>

using namespace std;
using namespace cv;

int main() {
    string img_path = "D:\\RDH_clean_repo\\Standard\\ZeldaColor_cropped.png";
    Mat img = imread(img_path, IMREAD_COLOR);
    if (img.empty()) { cerr << "错误：无法打开或找到图像文件！" << endl; return EXIT_FAILURE; }

    vector<Point2d> ec_psnr;

    for (int L = 10000; L <= 103000; L += 1000) {
        //cout << "\n载荷为：" << L << endl;
        RDH_hou scheme(img, L);
        scheme.generate_random_bits();

        int row = img.rows, col = img.cols;

        // 1) 边缘/角点 → 仅用于“预留不变三元组”的定位
        vector<Point> edges = scheme.detecting_edges();
        vector<Point> corners = scheme.identify_corners();
        vector<Point> fixed_region = scheme.merge_edges_and_corners(edges, corners);
        Mat fixed_mask = scheme.generate_mask(fixed_region);

        // 2) Lr 初值/步长
        int Lr = (int)(0.1 * L);
        int Lr_step = (int)(0.02 * L);

        bool success = false;

        while (Lr <= L) {
            for (int DT = 20; DT <= 50; DT += 5) {
                scheme.reset_img();
                scheme.reset_bits();

                // 2.1 预留 Lr 个不变三元组（在 fixed_mask 内）
                vector<Point> inv_coords; inv_coords.reserve(Lr);
                vector<int>   inv_blue_lsbs; inv_blue_lsbs.reserve(Lr);

                int need = Lr;
                for (int y = 0; y < row - 1 && need>0; ++y)
                    for (int x = 0; x < col - 1 && need>0; ++x)
                        if (fixed_mask.at<uchar>(y, x) == 255 && scheme.is_invariant_triplet(y, x)) {
                            inv_coords.push_back(Point(x, y));
                            inv_blue_lsbs.push_back(scheme.get_LSB(y, x, 0));
                            --need;
                        }
                if (need > 0) { cout << "预留不变三元组不足: " << inv_coords.size() << endl; continue; }
                // 不变三元组 LSB 入队
                scheme.append_to_queue(inv_blue_lsbs);

                // 2.2 计算全图 3×3 局部方差（灰度）
                Mat var = scheme.local_variance_map();

                // 2.3 把所有位置(排除边框一圈)的方差收集并升序
                struct Item { float v; int y, x; };
                vector<Item> items;
                items.reserve((row - 1) * (col - 1));
                for (int y = 0; y < row - 1; ++y)
                    for (int x = 0; x < col - 1; ++x)
                        items.push_back({ var.at<float>(y,x), y, x });
                sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.v < b.v; });

                // 2.4 设 ρ0 = 第 (L+Lr) 小的方差（若越界则取最大）
                size_t need_cnt = (size_t)min(L + Lr, (int)items.size());
                size_t rho_rank = (need_cnt == 0) ? 0 : (need_cnt - 1);

                // 逐步“ρ_T++”尝试（用 rank++ 精确模拟）
                bool embedded = false;
                while (rho_rank < items.size()) {
                    double rho_T = items[rho_rank].v;

                    // 根据 ρ_T 构建 payload 候选掩码（≤ ρ_T），且避开 inv_coords
                    Mat payload_mask = scheme.build_payload_mask_by_variance(var, rho_T, inv_coords);

                    // 真正嵌入
                    vector<int> tags; tags.reserve(L);
                    int mc = 0; bool done = false; int bit = 0;

                    for (int y = 0; y < row - 1 && !done; ++y) {
                        for (int x = 0; x < col - 1 && !done; ++x) {
                            if (payload_mask.at<uchar>(y, x) != 255) continue;

                            if (tags.empty() || tags.back() == 1) {
                                bit = scheme.get_next_bit();
                                if (bit == -1) { done = true; break; }
                            }

                            uchar gray_v = scheme.convert_to_grayscale(y, x);
                            vector<uchar> rv = scheme.adjacent_pixels(y, x, 2);
                            vector<uchar> bv = scheme.adjacent_pixels(y, x, 0);
                            vector<uchar> gv = scheme.adjacent_pixels(y, x);
                            vector<double> cr = scheme.calculate_polynomial_coefficients(gv, rv);
                            vector<double> cb = scheme.calculate_polynomial_coefficients(gv, bv);
                            uchar pr = scheme.polynomial_value(cr, gray_v);
                            uchar pb = scheme.polynomial_value(cb, gray_v);
                            uchar rr = scheme.calculate_predicted_value(pr, rv[0], rv[1]);
                            uchar rb = scheme.calculate_predicted_value(pb, bv[0], bv[1]);

                            int r2 = scheme.embed_data(y, x, rr, 2, bit);
                            int b2 = scheme.embed_data(y, x, rb, 0, mc);
                            if (r2 < 0 || r2>255 || b2 < 0 || b2>255) { tags.push_back(0); continue; }
                            int g2 = scheme.offset_grayscale(r2, b2, gray_v);
                            if (g2 < 0 || g2>255) { tags.push_back(0); continue; }
                            if (scheme.embedding_distortion(r2, g2, b2, y, x) > (double)DT) { tags.push_back(0); continue; }

                            // success
                            mc = scheme.error_correction_bit(y, x, gray_v);
                            scheme.get_img().at<Vec3b>(y, x)[2] = (uchar)r2;
                            scheme.get_img().at<Vec3b>(y, x)[0] = (uchar)b2;
                            scheme.get_img().at<Vec3b>(y, x)[1] = (uchar)g2;
                            tags.push_back(1);
                        }
                    }

                    // 若 bits 仍未用尽，则 ρ_T++（rank++）
                    if (!scheme.is_empty()) {
                        scheme.reset_img();
                        scheme.reset_bits();
                        rho_rank++;
                        //continue;
                    }

                    // 统计 tags 的信息熵（便于观察压缩上界）
                    int N = (int)tags.size();
                    int ones = (int)count(tags.begin(), tags.end(), 1);
                    int fails = N - ones;
                    double p1 = N ? (ones / (double)N) : 0.0;
                    double H = (p1 <= 0 || p1 >= 1) ? 0.0 : -(p1 * log2(p1) + (1 - p1) * log2(1 - p1));
                    /*cout << "DT=" << DT << ", rho_T(rank)=" << rho_rank << ", N=" << N
                        << ", 成功=" << ones << ", 失败=" << fails << ", p1=" << p1
                        << ", H=" << H << ", N*H≈" << llround(N * H) << " bits\n";*/

                    // 辅助信息压缩并写入预留不变三元组
                    vector<unsigned char> seq = serialize_data(N, mc, tags);
                    vector<unsigned char> cmp = compress_data(seq, seq.size() * 8ULL);
                    size_t bits = cmp.size() * 8ULL;
                    //cout << "压缩后数据位:" << bits << " 压缩前数据位:" << (seq.size() * 8ULL) << endl;

                    if (bits > (size_t)Lr) {
                        // ρ_T 还不够大：继续 rank++
                        scheme.reset_img();
                        scheme.reset_bits();
                        rho_rank++;
                        //continue;
                    }

                    vector<int> cbits = extract_compressed_bits(cmp);
                    for (size_t i = 0; i < inv_coords.size(); ++i) {
                        int y = inv_coords[i].y, x = inv_coords[i].x;
                        uchar base = scheme.get_img().at<Vec3b>(y, x)[0] & 0xFE;
                        scheme.get_img().at<Vec3b>(y, x)[0] = base | ((i < cbits.size()) ? (cbits[i] & 1) : 0);
                    }

                    embedded = true;
                    break; // ρ_T 成功
                }

                if (embedded) { success = true; break; } // DT 成功
            }

            if (success) break;
            Lr += Lr_step;
        }

        if (!success) {
            cout << "The supplementary information has exceeded the information itself!\n"
                << "Failed to generate the marked image!\n";
        }

        double psnr = PSNR(img, scheme.get_img());
        ec_psnr.push_back(Point2d(L, psnr));
        cout << "psnr: " << psnr << endl;
    }

    size_t dot_position = img_path.find_last_of('.');
    if (dot_position == std::string::npos)
    {
        std::cerr << "错误：路径中未找到扩展名！" << std::endl;
        return -1;
    }
    size_t slash_position = img_path.find_last_of('/\\');
    if (slash_position == std::string::npos)
    {
        std::cerr << "错误：路径中未找到分隔符！" << std::endl;
        return -1;
    }
    if (dot_position <= slash_position)
    {
        std::cerr << "错误：点号位置无效！" << std::endl;
        return -1;
    }

    std::string filename = img_path.substr(slash_position + 1, dot_position - slash_position - 1) + ".csv";

    std::ofstream outFile(filename);
    if (!outFile.is_open())
    {
        std::cerr << "文件打开失败：" << filename << std::endl;
        return EXIT_FAILURE;
    }
    outFile << std::fixed << std::setprecision(4);
    outFile << "Embeded bitsm,PSNR\n";
    for (const auto& pt : ec_psnr)
    {
        outFile << pt.x << "," << pt.y << "\n";
    }
    outFile.close();




    return EXIT_SUCCESS;
}
