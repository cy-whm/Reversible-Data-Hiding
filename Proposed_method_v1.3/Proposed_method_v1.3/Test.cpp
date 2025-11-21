#include "v1.3.h"

int main() {
    std::string img_path = "D:\\Thesis_picture\\coast_cropped.png";
    cv::Mat original_img = cv::imread(img_path, cv::IMREAD_COLOR);
    if (original_img.empty()) {
        std::cerr << "Error! Unable to read the image!\n";
        return EXIT_FAILURE;
    }

    // 亮度阈值（与原实现一致）
    std::vector<int> intervals; intervals.reserve(5);
    enum Brightness_threshold_interval { interval0 = 48, interval1 = 94, interval2 = 145, interval3 = 198, infinity = 255 };
    intervals.push_back(interval0);
    intervals.push_back(interval1);
    intervals.push_back(interval2);
    intervals.push_back(interval3);
    intervals.push_back(infinity);

    enum num_of_predictor { num1 = 1, num2, num3, num4, num5, num6 };
    enum range { r1 = 1, r2, r3, r4, r5 };

    std::vector<cv::Point2d> ec_psnr;
    ec_psnr.reserve(5);

    for (int payload = 10000; payload <= 50000; payload += 1000) {
        RDH_wang scheme(original_img, payload);
        scheme.generate_random_bits();

        double max_psnr = 0.0;
        std::vector<int> coes(num6, 0);

        for (coes[0] = -r5; coes[0] <= r5; ++coes[0]) {
            for (coes[1] = -r5; coes[1] <= r5; ++coes[1]) {
                if (coes[0] + coes[1] != 1) continue;
                // std::cout << "---- coes: " << coes[0] << "," << coes[1] << " ----\n";

                bool capacity_unable_flag = false;

                std::array<double, 3> p = { 0.635, 0.123, 0.242 }; // B,G,R
                scheme.allocate_payload(p);

                bool committed = false;
                for (int ch = 0; ch < original_img.channels(); ++ch) {
                    committed = false;
                    // std::cout << "ch=" << ch << "\n";
                    for (int layer = 0; layer < 2; ++layer) {
                        committed = false;
                        // std::cout << "layer=" << layer << "\n";

                        // 位置图 → 压缩
                        int count_loc = 0; // 记录位置图中1的个数
                        std::vector<int> loc_map = scheme.derive_location_map(ch, layer, count_loc);
                        std::vector<unsigned char> seq = scheme.PACK_BIT(loc_map, 1);
                        std::vector<unsigned char> seq_zip = scheme.compression(seq, loc_map.size());
                        //std::cout << "压缩后的位置图大小为：" << seq_zip.size()*8 << std::endl;
                        //std::cout << "位置图中1的总数为：" << count_loc << std::endl;


                        // 直方图
                        scheme.derive_histogram(ch, layer, coes);

                        // 计算 conflict_by_b和skip_by_b（按你折中方案）
                        std::array<int, 8> conflict_by_b{}, skip_by_b{};
                        for (int b = 0; b < 8; ++b) {
                            conflict_by_b[b] = (int)scheme.estimate_the_conflict(ch, layer, b, intervals, coes);
                            skip_by_b[b] = (int)scheme.derive_inoperable_pixels(ch, layer, b, intervals, coes);
                        }

                        // 选择最优 (a,b)
                        double minimize = std::numeric_limits<double>::max();
                        int a_opt = 0, b_opt = 0;

                        std::queue<int> embed_capacity;
                        scheme.extract_half_capacity(embed_capacity, ch, layer);

                        int max_EC = 0;

                        /*std::size_t un = 0;
                        std::size_t h = 0;
                        std::size_t ct = 0;
                        std::size_t z = 0;
                        bool l = false;

                        std::vector<std::size_t> EC_eff_record;
                        std::vector<std::size_t> need_bits_record;*/

                        for (int a = -8; a < 0; ++a) {
                            for (int b = 0; b < 8; ++b) {
                                const std::size_t EC = scheme.embedding_capacity(a, b);
                                if (static_cast<int>(EC) > max_EC) max_EC = static_cast<int>(EC);

                                // 预留：载荷 + 118 + 位置图 + 冲突上界 - 不能用的个数
                                long long EC_eff_s = (long long)EC - (long long)skip_by_b[b];
                                if (EC_eff_s <= 0) continue;

                                const std::size_t EC_eff = (std::size_t)EC_eff_s;
                                const std::size_t need_bits = embed_capacity.size() + 118 + seq_zip.size() * 8 + (std::size_t)conflict_by_b[b];
                                /*EC_eff_record.push_back(EC_eff);
                                need_bits_record.push_back(need_bits);*/
                                if (EC_eff < need_bits) continue;

                                const double ED = scheme.embedding_distortion(a, b, scheme.get_last_idx_in_layer(layer));
                                const double tmp = static_cast<double>(scheme.get_last_embedded_idx(a, b)) / static_cast<double>(EC) * ED;

                                if (tmp < minimize) { minimize = tmp; a_opt = a; b_opt = b; 

                              /*  un = skip_by_b[b];
                                h = EC_eff;
                                ct = (std::size_t)conflict_by_b[b];
                                z = need_bits;
                                l = true;*/

                                }
                            }
                        }

                        // 快速整体兜底（容量极端不足则跳过本通道/层）
                        const int needed_bits =
                            static_cast<int>(embed_capacity.size()) + 118
                            + static_cast<int>(seq_zip.size()) * 8
                            + static_cast<int>(conflict_by_b.at(b_opt)); // 边界安全

                        if (max_EC < needed_bits) {
                            //std::cout << "最大容量为：" << max_EC << "  " << "载荷需求为：" << static_cast<int>(embed_capacity.size() + 118 + seq_zip.size() * 8 + 1024) << std::endl;
                            //std::cout << "最大容量不够，跳过" << std::endl;
                            capacity_unable_flag = true;
                            //scheme.reset_histogram();
                            break;
                        }

                        //if (l) {
                        //    std::cout << "coes[0]=" << coes[0] << " coes[1]=" << coes[1]
                        //        << " 最佳扩展仓: " << a_opt << "," << b_opt
                        //        <<"最大容量*=" <<max_EC
                        //        << "最佳扩展仓的容量*=" << scheme.get_bin_frequency(a_opt) + scheme.get_bin_frequency(b_opt)
                        //        << " EC_eff*=" << h
                        //        << " 需求*=" << z
                        //        << " 估计skip*=" << un
                        //        << " 估计冲突*=" << ct
                        //        << " 压缩后位置图*=" << seq_zip.size() * 8  // 这项和 β 无关，保持一致
                        //        << std::endl;
                        //}
                        //else
                        //{
                        //    std::cout << "未选出最佳扩展仓" << "原因：" << std::endl;
                        //    for (int i = 0; i < EC_eff_record.size(); ++i)
                        //    {
                        //        std::cout << "EC_eff*=" << EC_eff_record[i] << " " << "need_bits*=" << need_bits_record[i] << " ";
                        //        if (EC_eff_record[i] < need_bits_record[i])
                        //        {
                        //            std::cout << "EC_eff<need_bits?" << " " << "是" << std::endl;
                        //        }
                        //        else
                        //        {
                        //            std::cout << "EC_eff<need_bits?" << " " << "否" << std::endl;
                        //        }
                        //    }
                        //}

                        // 逐阈值嵌入
                        bool brightness_flag = false;
                        for (int i = 0; i < static_cast<int>(intervals.size()); ++i) {
                            if (!brightness_flag) {
                                // 回滚时重构安全图像
                                loc_map = scheme.derive_location_map(ch, layer, count_loc);
                            }

                            // 阈值图（不再压缩）
                            std::vector<uint8_t> threshold_map = scheme.derive_brightness_t_map(ch, layer, intervals[i], b_opt, coes);

                            // 辅助信息长度（与你的位宽一致）
                            const std::size_t c = scheme.get_bin_frequency(a_opt) + scheme.get_bin_frequency(b_opt);
                            const std::size_t aux_bits =
                                static_cast<std::size_t>(
                                    18 + 18 + 2 * 4 + 8 + 20 + 3 * 6 + 14
                                    + seq_zip.size() * 8
                                    + 14                               // S_CBM
                                    + threshold_map.size()             // 阈值图
                                    );

                            // DEBUG:
                            // std::cout << "max_EC="<<max_EC<<", S_CBM="<<threshold_map.size()
                            //           <<", need="<<(embed_capacity.size()+aux_bits)<<"\n";

                            if (c < (embed_capacity.size() + aux_bits)) {
                                capacity_unable_flag = true;
                                //scheme.reset_histogram();
                                break;
                            }

                            const int real_row = original_img.rows - 1;
                            const int real_col = original_img.cols - 1;

                            int N_end = 0;
                            bool embed_complete = false;
                            int y_cur = 1, x_cur = 1;

                            // 第一次嵌入：有效载荷
                            for (int y = 1; y < real_row; ++y) {
                                for (int x = 1; x < real_col; ++x) {
                                    if (embed_capacity.empty()) { embed_complete = true; break; }
                                    if (((y + x) & 1) != layer) continue;

                                    const int bit = embed_capacity.front();
                                    const int flag = scheme.embed_data(y, x, bit, ch, a_opt, b_opt, coes, intervals[i], layer);
                                    if (flag == -1) { std::cerr << "embed failed at (" << y << "," << x << ")\n"; return EXIT_FAILURE; }
                                    if (flag == 1) { ++N_end; continue; }

                                    embed_capacity.pop();
                                    ++N_end;
                                    x_cur = x;
                                }
                                if (embed_complete) { y_cur = y; break; }
                            }
                            if (!embed_capacity.empty()) {
                                scheme.reset_work();
                                scheme.reset_load_of_layer(embed_capacity);
                                continue; // 提升阈值继续
                            }

                            // 取前 S_aux 个像素 LSB，入队并二次嵌入
                            std::vector<int> LSB_of_pixels;  LSB_of_pixels.reserve(aux_bits);
                            std::vector<cv::Point> locs;     locs.reserve(aux_bits);

                            int cnt = 1;
                            for (int y = 0; y < original_img.rows && cnt <= static_cast<int>(aux_bits); ++y) {
                                for (int x = 0; x < original_img.cols && cnt <= static_cast<int>(aux_bits); ++x) {
                                    LSB_of_pixels.push_back(scheme.get_LSB(ch, y, x));
                                    locs.emplace_back(x, y);
                                    ++cnt;
                                }
                            }
                            for (const int v : LSB_of_pixels) embed_capacity.push(v);

                            // 从上一位置往后继续
                            if (++x_cur >= real_col) {
                                x_cur = 1;
                                if (++y_cur >= real_row) { 
                                    capacity_unable_flag = true;
                                    break;
                                    //std::cerr << "pixels exhausted.\n"; return EXIT_FAILURE; 
                                }
                            }

                            embed_complete = false;
                            for (int y = y_cur; y < real_row; ++y) {
                                const int x0 = (y == y_cur ? x_cur : 1);
                                for (int x = x0; x < real_col; ++x) {
                                    if (embed_capacity.empty()) { embed_complete = true; break; }
                                    if (((y + x) & 1) != layer) continue;

                                    const int bit = embed_capacity.front();
                                    const int flag = scheme.embed_data(y, x, bit, ch, a_opt, b_opt, coes, intervals[i], layer);
                                    if (flag == -1) { std::cerr << "embed failed at (" << y << "," << x << ")\n"; return EXIT_FAILURE; }
                                    if (flag == 1) { ++N_end; continue; }

                                    embed_capacity.pop();
                                    ++N_end;
                                }
                                if (embed_complete) break;
                            }
                            if (!embed_capacity.empty()) {
                                scheme.reset_work();
                                scheme.reset_load_of_layer(embed_capacity);
                                continue; // 提升阈值继续
                            }

                            // ---- 辅助信息打包并写回 LSB ----
                            scheme.EXTRACT_BIT(aux_bits, 18);
                            scheme.EXTRACT_BIT(N_end, 18);
                            scheme.EXTRACT_BIT(a_opt, 4);
                            scheme.EXTRACT_BIT(b_opt, 4);
                            scheme.EXTRACT_BIT(intervals[i], 8);

                            // 预测器编码（与你原样占位一致）
                            scheme.EXTRACT_BIT(0, 1);
                            scheme.EXTRACT_BIT(01, 2);
                            scheme.EXTRACT_BIT(011, 3);
                            scheme.EXTRACT_BIT(0111, 4);
                            scheme.EXTRACT_BIT(01111, 5);
                            scheme.EXTRACT_BIT(11111, 5);

                            for (const auto& x : coes) scheme.EXTRACT_BIT(x, 3);

                            const std::size_t S_CLM = seq_zip.size() * 8;
                            scheme.EXTRACT_BIT(S_CLM, 14);

                            for (const auto& x : seq_zip) scheme.EXTRACT_BIT(x, 8);

                            const std::size_t S_TBS = threshold_map.size();
                            scheme.EXTRACT_BIT(S_TBS, 14);

                            for (const auto& x : threshold_map) scheme.EXTRACT_BIT(x, 1);

                            scheme.substitute_LSB(ch, locs);

                            brightness_flag = true;
                            committed = true;

                            // 当前层完成
                            scheme.reset_histogram();
                            scheme.reset_aux();
                        } // end for intervals
                        scheme.reset_histogram();
                        scheme.reset_aux();
                        if (capacity_unable_flag) break;
                    } // layer
                    if (capacity_unable_flag) break;
                } // ch

                if (capacity_unable_flag) {
                    scheme.reset_work();
                    scheme.reset_bits();
                    continue; // 换下一组 coes
                }

                cv::Mat diff;
                cv::absdiff(original_img, scheme.get_img(), diff);
                std::vector<cv::Mat> chs;
                cv::split(diff, chs);
                cv::Mat any = (chs[0] | chs[1] | chs[2]);
                if (cv::countNonZero(any) == 0) {
                    // 没有发生任何改动，跳过这组 coes
                    scheme.reset_work();
                    scheme.reset_bits();
                    continue;
                }
                if (!committed) {
                    scheme.reset_work();
                    scheme.reset_bits();
                    continue; // 跳过这组 coes
                }

                const double psnr = cv::PSNR(original_img, scheme.get_img());
                if (!std::isfinite(psnr) || psnr > 100.0) { /* 跳过异常值 */ continue; }
                if (psnr > max_psnr) max_psnr = psnr;

                scheme.reset_work();
                scheme.reset_bits();
            } // coes[1]
        }     // coes[0]

        std::cout << "max_psnr = " << max_psnr << "\n";
        ec_psnr.emplace_back(payload, max_psnr);
    }

    // 写 CSV
    fs::path in_path(img_path);
    if (!in_path.has_stem()) {
        std::cerr << "无法解析文件名（无扩展）。\n";
        return EXIT_FAILURE;
    }

    fs::path out_dir = fs::current_path();
    fs::path out_path = out_dir / (in_path.stem().string() + ".csv");

    std::ofstream outFile(out_path.string());
    if (!outFile.is_open()) {
        std::cerr << "文件打开失败: " << out_path << "\n";
        return EXIT_FAILURE;
    }
    outFile << std::fixed << std::setprecision(4);
    outFile << "Embedded bitsm,PSNR\n";
    for (const auto& pt : ec_psnr) outFile << pt.x << "," << pt.y << "\n";
    outFile.close();

    std::cout << "CSV 已保存至: " << out_path << "\n";
    return EXIT_SUCCESS;
}
