#include "Ablation_experiment_5.h"

#define ACDM 1
//#define CDM 0

int main()
{
    std::string img_path = "D:\\RDH_clean_repo\\Kodak\\kodim20.png";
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

    // 预测器系数
    std::vector<int> coes; coes.reserve(6);
    enum predictor_coefficients { coe0 = 1, coe1 = 4, coe2 = 0, coe3 = 1, coe4 = 4, coe5 = 10 };
    coes.push_back(coe0);
    coes.push_back(coe1);
    coes.push_back(coe2);
    coes.push_back(coe3);
    coes.push_back(coe4);
    coes.push_back(coe5);

    std::vector<cv::Point2d> ec_psnr;
    ec_psnr.reserve(40);

    for (int payload = 20000; payload <= 20000; payload += 1000) {
        RDH_wang scheme(original_img, payload);
        scheme.generate_random_bits();

        double max_psnr = 0.0;

        bool capacity_unable_flag = false;

        std::array<double, 3> p = { 0.635, 0.123, 0.242 }; // B,G,R
        //std::array<double, 3> p = { 0.0,0.0,1.0 };
        scheme.allocate_payload(p);

        bool committed = false;
        for (int ch =0; ch < original_img.channels(); ++ch) {
            committed = false;
            for (int layer = 0; layer < 2; ++layer) {
                committed = false;
                // 位置图 → 压缩
                std::vector<int> loc_map = scheme.location_map_all_function(ch, layer);
                std::vector<unsigned char> seq = scheme.PACK_BIT(loc_map, 1);
                std::vector<unsigned char> seq_zip = scheme.compression(seq, loc_map.size());

                std::cout << "压缩后的位置图大小为：" << seq_zip.size() * 8 << std::endl;

                // 直方图
                scheme.hist_all_function(ch, layer);

                // 计算 conflict_by_b和skip_by_b
                std::array<int, 8> conflict_by_b{}, skip_by_b{};
                for (int b = 0; b < 8; ++b) {
                    conflict_by_b[b] = (int)scheme.estimate_the_conflict(ch, layer, b, intervals);
                    skip_by_b[b] = (int)scheme.derive_inoperable_pixels(ch, layer, b, intervals);
                }

                // 选择最优 (a,b)
                double minimize = std::numeric_limits<double>::max();
                int a_opt = 0, b_opt = 0;
                int a_max = 0, b_max = 0;
                std::size_t EC_max = 0;

                std::queue<int> embed_capacity;
                scheme.extract_half_capacity(embed_capacity, ch, layer);

                std::size_t aux_fixed = 18 + 18 + 2 * 4 + 20 + 14 + 14 + 8 + 5 * 6; // 辅助信息大小18，最佳扩展仓2*4，亮度阈值8，预测器序列20，预测器系数5*6，最后嵌入的索引18，压缩后位置图大小14，标签序列大小14
#ifdef ACDM
                for (int a = -1; a >= -8; --a) {
                    for (int b = 0; b < 8; ++b) {
                        //std::cout << "仓a"<<a<<" "<<"容量为：" << scheme.get_bin_frequency(a) <<" " <<"仓b"<<b<<" "<<"的容量为："<<scheme.get_bin_frequency(b)<< std::endl;
                        const std::size_t EC = scheme.get_bin_frequency(a) + scheme.get_bin_frequency(b);
                        if (EC > EC_max) {
                            EC_max = EC;
                            a_max = a;
                            b_max = b;
                        }

                        // 预留：载荷 + 118 + 位置图 + 冲突上界 - 不能用的个数
                        long long EC_eff_s = (long long)EC - (long long)skip_by_b[b];
                        if (EC_eff_s <= 0) continue;

                        const std::size_t EC_eff = (std::size_t)EC_eff_s;
                        const std::size_t need_bits = embed_capacity.size() + aux_fixed + seq_zip.size() * 8 + (std::size_t)conflict_by_b[b];
                        if (EC_eff < need_bits) continue;

                        const double ED = scheme.embedding_distortion(a, b, scheme.get_last_idx_in_layer(layer));
                        const double tmp = static_cast<double>(scheme.get_last_embedded_idx(a, b)) / static_cast<double>(EC) * ED;

                        if (tmp < minimize) {
                            minimize = tmp;
                            a_opt = a;
                            b_opt = b;
                        }
                    }
                }
#endif

#ifdef CDM
                for (int a = -1; a >= -8; --a) {
                    for (int b = 0; b < 8; ++b) {
                        const std::size_t EC = scheme.get_bin_frequency(a) + scheme.get_bin_frequency(b);

                        const std::size_t need_bits = embed_capacity.size() + 78 + seq_zip.size() * 8;
                        if (EC < need_bits) continue;

                        const std::size_t SHIFTED = scheme.get_shifted(a, b);
                        const double tmp = static_cast<double>(SHIFTED) / static_cast<double>(EC);

                        if (tmp < minimize) {
                            minimize = tmp;
                            a_opt = a;
                            b_opt = b;
                        }
                    }
                }
#endif

                std::cout << "a_max=" << a_max << ":" << scheme.get_bin_frequency(a_max) << " " << "b_max=" << b_max << ":" << scheme.get_bin_frequency(b_max) << std::endl;
                // 逐阈值嵌入
                bool brightness_flag = false;
                for (int i = 4; i < static_cast<int>(intervals.size()); ++i) {
                    committed = false;
                    if (!brightness_flag) {
                        // 回滚时重构安全图像
                        loc_map = scheme.location_map_all_function(ch, layer);
                    }

                    // 标签序列
                    std::vector<uint8_t> threshold_brigntness_sequence = scheme.derive_threshold_of_brightness_sequence(ch, layer, intervals[i], b_opt, i);

                    // 辅助信息长度（与位宽一致）
                    std::size_t c = 0;
                    if (a_opt == b_opt) c = scheme.get_bin_frequency(a_opt);
                    else                c = scheme.get_bin_frequency(a_opt) + scheme.get_bin_frequency(b_opt);
                    std::size_t c_eff = c - skip_by_b[b_opt];
                    const std::size_t aux_bits =
                        static_cast<std::size_t>(
                            aux_fixed  // 固定数量的辅助信息
                            + seq_zip.size() * 8 + threshold_brigntness_sequence.size()
                            );
                    std::cout << "通道：" << ch << " " << "层数：" << layer << std::endl;
                    std::cout << "扩展仓a：" << a_opt << " " << "扩展仓b：" << b_opt << std::endl;
                    std::cout 
                        << "有效容量(减去最大跳过个数)为：" << c_eff << " " 
                        << "载荷：" << payload << " " 
                        << "embed_capacity.size()：" << embed_capacity.size() << " " 
                        << "最大跳过个数为：" << skip_by_b[b_opt] << " " 
                        << "实际冲突个数(标签序列大小)为：" << threshold_brigntness_sequence.size() << " " 
                        << "辅助信息大小：" << aux_bits << " " 
                        << "总大小为：" << embed_capacity.size() + aux_bits 
                        << std::endl;
                    if (c_eff < (embed_capacity.size() + aux_bits)) {
                        std::cout << "容量不够0：" << std::endl;
                        capacity_unable_flag = true;
                        break;
                    }

                    const int real_row = original_img.rows - SAFE_ROW;
                    const int real_col = original_img.cols - SAFE_COL;

                    int N_end = 0;
                    bool embed_complete = false;
                    int y_cur = SAFE_ROW, x_cur = SAFE_COL;

                    int s_count = 0;
                    int i_count = 0;
                    int e_count = 0;

                    // 第一次嵌入：有效载荷
                    for (int y = SAFE_ROW; y < real_row; ++y) {
                        for (int x = SAFE_COL; x < real_col; ++x) {
                            if (embed_capacity.empty()) { embed_complete = true; break; }
                            if (((y + x) & 1) != layer) continue;

                            const int bit = embed_capacity.front();
                            const int flag = scheme.embed_data_Abla_all_function(ch, layer, y, x, a_opt, b_opt, bit, intervals[i], s_count, i_count, e_count);
                            if (flag == -1) { std::cerr << "embed failed at (" << y << "," << x << ")\n"; return EXIT_FAILURE; }
                            if (flag == 1) { ++N_end; continue; }

                            embed_capacity.pop();
                            ++N_end;
                            x_cur = x;
                        }
                        if (embed_complete) { y_cur = y; break; }
                    }
                    if (!embed_capacity.empty()) {
                        scheme.reset_progress();
                        scheme.reset_load_of_layer(embed_capacity);
                        std::cout << "增大阈值1" << std::endl;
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
                        x_cur = SAFE_COL;
                        if (++y_cur >= real_row) {
                            capacity_unable_flag = true;
                            break;
                        }
                    }

                    embed_complete = false;
                    for (int y = y_cur; y < real_row; ++y) {
                        const int x0 = (y == y_cur ? x_cur : SAFE_COL);
                        for (int x = x0; x < real_col; ++x) {
                            if (embed_capacity.empty()) { embed_complete = true; break; }
                            if (((y + x) & 1) != layer) continue;

                            const int bit = embed_capacity.front();
                            const int flag = scheme.embed_data_Abla_all_function(ch, layer, y, x, a_opt, b_opt, bit, intervals[i], s_count, i_count, e_count);
                            if (flag == -1) { std::cerr << "embed failed at (" << y << "," << x << ")\n"; return EXIT_FAILURE; }
                            if (flag == 1) { ++N_end; continue; }

                            embed_capacity.pop();
                            ++N_end;
                        }
                        if (embed_complete) break;
                    }
                    std::cout << "移位总数为：" << s_count << " " << "不变总数为：" << i_count << " " << "嵌入总数为：" << e_count << std::endl;
                    if (!embed_capacity.empty()) {
                        scheme.reset_aux();
                        scheme.reset_progress();
                        scheme.reset_load_of_layer(embed_capacity);
                        std::cout << "增大阈值2" << std::endl;
                        continue; // 提升阈值继续
                    }
                    std::cout << "移位总数为：" << s_count << " " << "不变总数为：" << i_count << " " << "嵌入总数为：" << e_count << std::endl;

                    // ---- 辅助信息打包并写回 LSB ----
                    scheme.EXTRACT_BIT(aux_bits, 18);
                    scheme.EXTRACT_BIT(N_end, 18);
                    scheme.EXTRACT_BIT(a_opt, 4);
                    scheme.EXTRACT_BIT(b_opt, 4);

                    // 预测器编码（与你原样占位一致）
                    scheme.EXTRACT_BIT(0, 1);
                    scheme.EXTRACT_BIT(01, 2);
                    scheme.EXTRACT_BIT(011, 3);
                    scheme.EXTRACT_BIT(0111, 4);
                    scheme.EXTRACT_BIT(01111, 5);
                    scheme.EXTRACT_BIT(11111, 5);

                    const std::size_t S_CLM = seq_zip.size() * 8;
                    scheme.EXTRACT_BIT(S_CLM, 14);

                    for (const auto& x : seq_zip) scheme.EXTRACT_BIT(x, 8);

                    const std::size_t S_TBS = threshold_brigntness_sequence.size() * 8;
                    scheme.EXTRACT_BIT(S_TBS, 14);

                    for (const auto& x : threshold_brigntness_sequence) scheme.EXTRACT_BIT(x, 1);

                    scheme.EXTRACT_BIT(intervals[i], 8);
                    
                    for (const auto& x : coes) scheme.EXTRACT_BIT(x, 5);

                    scheme.substitute_LSB(ch, locs);

                    // 保存当前工作进度
                    scheme.save_progress();

                    // 阈值内完成
                    committed = true;
                    break;
                }
                // 当前层完成
                scheme.reset_histogram();
                scheme.reset_aux();
                // 出亮度阈值循环需要检查是否完成嵌入工作
                if (!embed_capacity.empty())
                {
                    capacity_unable_flag = true;
                    break;
                }
            }
            if (capacity_unable_flag) break;
        }
        if (!committed) {
            std::cout << "max_psnr = " << max_psnr << "\n";
            ec_psnr.emplace_back(payload, max_psnr);

            scheme.reset_work();
            scheme.reset_bits();
            continue;
        }

        cv::Mat diff;
        cv::absdiff(original_img, scheme.get_img(), diff);
        std::vector<cv::Mat> chs;
        cv::split(diff, chs);
        cv::Mat any = (chs[0] | chs[1] | chs[2]);
        if (cv::countNonZero(any) == 0) {
            // 没有发生任何改动
            std::cout << "max_psnr = " << max_psnr << "\n";
            ec_psnr.emplace_back(payload, max_psnr);

            scheme.reset_work();
            scheme.reset_bits();
            continue;
        }

        const double psnr = cv::PSNR(original_img, scheme.get_img());
        if (!std::isfinite(psnr) || psnr > 100.0) {
            std::cout << "max_psnr = " << max_psnr << "\n";
            ec_psnr.emplace_back(payload, max_psnr);

            scheme.reset_work();
            scheme.reset_bits();
            /* 跳过异常值 */ continue;
        }

        if (psnr > max_psnr) max_psnr = psnr;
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
    fs::path out_path = out_dir / (in_path.stem().string() + "_non" + ".csv");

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

    return 0;
}