#include"BoOu_scheme.h"

int main()
{
	std::string img_path = "D:\\Thesis_picture\\lena_color_512.tif";
	cv::Mat original_BGRimg = cv::imread(img_path, cv::IMREAD_COLOR);
	if (original_BGRimg.empty())
	{
		std::cout << "无法打开图像文件！" << std::endl;
		return EXIT_FAILURE;
	}

	// 2) BGR -> YCrCb，并拆分通道（OpenCV 顺序是 [Y, Cr, Cb]）
	cv::Mat ycrcb;
	cv::cvtColor(original_BGRimg, ycrcb, cv::COLOR_BGR2YCrCb);

	std::vector<cv::Mat> ch(3);
	cv::split(ycrcb, ch);
	cv::Mat Y = ch[0].clone(); // 单通道 CV_8UC1
	cv::Mat Cr = ch[1];         // 原样保留
	cv::Mat Cb = ch[2];

	int histograms = 16;  // 生成直方图的个数

	std::vector<cv::Point2d> ec_psnr;
	for (int payload = 10000; payload <= 50000; payload += 1000)
	{
		RDH_ou scheme(Y, payload, histograms);
		scheme.generate_random_bits();

		bool flag = false;
		for (int layer = 0; layer < 2; ++layer)
		{
			// 划分阈值间隔，12位
			std::vector<int> intervals(scheme.divide_threshold_intervals(layer)); 
			scheme.derive_multiple_histograms(layer, intervals);


			std::vector<int> d(histograms);
			std::vector<int> b(histograms);
			int end_flag = 0;

			// 记录优化函数值的变量初始化为最大值
			double minimum = std::numeric_limits<double>::max();
			// 子直方图对应的最优扩展仓个数，3位
			std::vector<int> d_opt;
			std::vector<int> b_opt;
			// 提前将当前层所需的一半载荷取出备用
			std::queue<int> embedding_capacity;
			scheme.extract_half_capacity(embedding_capacity, layer);
			// 最大扩展仓个数，3位
			int d_max = 0;
			// 确定上限
			int upper_bound = 4;
			int max_EC = 0;
			for (d[0] = 1; d[0] < 5; ++d[0]) {
				if (end_flag)
				{
					if (d[0] == end_flag)
					{
						// 提前结束
						break;
					}
				}
				for (d[1] = 1; d[1] <= d[0]; ++d[1]) {
					for (d[2] = 1; d[2] <= d[1]; ++d[2]) {
						for (d[3] = 1; d[3] <= d[2]; ++d[3]) {
							for (d[4] = 1; d[4] <= d[3]; ++d[4]) {
								for (d[5] = 1; d[5] <= d[4]; ++d[5]) {
									for (d[6] = 1; d[6] <= d[5]; ++d[6]) {
										for (d[7] = 1; d[7] <= d[6]; ++d[7]) {
											for (d[8] = 1; d[8] <= d[7]; ++d[8]) {
												for (d[9] = 1; d[9] <= d[8]; ++d[9]) {
													for (d[10] = 1; d[10] <= d[9]; ++d[10]) {
														for (d[11] = 1; d[11] <= d[10]; ++d[11]) {
															for (d[12] = 1; d[12] <= d[11]; ++d[12]) {
																for (d[13] = 1; d[13] <= d[12]; ++d[13]) {
																	for (d[14] = 1; d[14] <= d[13]; ++d[14]) {
																		for (d[15] = 1; d[15] <= d[14]; ++d[15]) {
																			int max_capacity = scheme.calculate_max_capacity(d);
																			if (max_capacity < embedding_capacity.size())
																			{
																				continue;
																			}
																			if (end_flag == 0)
																			{
																				// 根据论文，当找到满足载荷的最小d[0]之后，只需再遍历d[0]+1的所有情况即可，结束标签就是d[0]+2
																				end_flag = d[0] + 2;
																			}
																			for (b[0] = d[0] - 1; b[0] <= d[0] + upper_bound; ++b[0]) {
																				if (b[0] == d[0] + upper_bound) b[1] = d[1] + upper_bound;
																				else b[1] = b[0];
																				for (; b[1] <= d[1] + upper_bound; ++b[1]) {
																					if (b[1] == d[1] + upper_bound) b[2] = d[2] + upper_bound;
																					else b[2] = b[1];
																					for (; b[2] <= d[2] + upper_bound; ++b[2]) {
																						if (b[2] == d[2] + upper_bound) b[3] = d[3] + upper_bound;
																						else b[3] = b[2];
																						for (; b[3] <= d[3] + upper_bound; ++b[3]) {
																							if (b[3] == d[3] + upper_bound) b[4] = d[4] + upper_bound;
																							else b[4] = b[3];
																							for (; b[4] <= d[4] + upper_bound; ++b[4]) {
																								if (b[4] == d[4] + upper_bound) b[5] = d[5] + upper_bound;
																								else b[5] = b[4];
																								for (; b[5] <= d[5] + upper_bound; ++b[5]) {
																									if (b[5] == d[5] + upper_bound) b[6] = d[6] + upper_bound;
																									else b[6] = b[5];
																									for (; b[6] <= d[6] + upper_bound; ++b[6]) {
																										if (b[6] == d[6] + upper_bound) b[7] = d[7] + upper_bound;
																										else b[7] = b[6];
																										for (; b[7] <= d[7] + upper_bound; ++b[7]) {
																											if (b[7] == d[7] + upper_bound) b[8] = d[8] + upper_bound;
																											else b[8] = b[7];
																											for (; b[8] <= d[8] + upper_bound; ++b[8]) {
																												if (b[8] == d[8] + upper_bound) b[9] = d[9] + upper_bound;
																												else b[9] = b[8];
																												for (; b[9] <= d[9] + upper_bound; ++b[9]) {
																													if (b[9] == d[9] + upper_bound) b[10] = d[10] + upper_bound;
																													else b[10] = b[9];
																													for (; b[10] <= d[10] + upper_bound; ++b[10]) {
																														if (b[10] == d[10] + upper_bound) b[11] = d[11] + upper_bound;
																														else b[11] = b[10];
																								 						for (; b[11] <= d[11] + upper_bound; ++b[11]) {
																															if (b[11] == d[11] + upper_bound) b[12] = d[12] + upper_bound;
																															else b[12] = b[11];
																															for (; b[12] <= d[12] + upper_bound; ++b[12]) {
																																if (b[12] == d[12] + upper_bound) b[13] = d[13] + upper_bound;
																																else b[13] = b[12];
																																for (; b[13] <= d[13] + upper_bound; ++b[13]) {
																																	if (b[13] == d[13] + upper_bound) b[14] = d[14] + upper_bound;
																																	else b[14] = b[13];
																																	for (; b[14] <= d[14] + upper_bound; ++b[14]) {
																																		if (b[14] == d[14] + upper_bound) b[15] = d[15] + upper_bound;
																																		else b[15] = b[14];
																																		for (; b[15] <= d[15] + upper_bound; ++b[15]) {
																																			int EC = scheme.calculate_capacity(d, b, upper_bound);
																																			if (EC > max_EC)
																																			{
																																				max_EC = EC;
																																			}
																																			if (EC < embedding_capacity.size())
																																			{
																																				continue;
																																			}
																																			double ED = scheme.calculate_distortion(d, b, upper_bound);
																																			double temp = ED / static_cast<double>(EC);
																																			if (temp < minimum)
																																			{
																																				minimum = temp;
																																				d_opt = d;
																																				b_opt = b;
																																				d_max = d[0];

																																			}
																																		}
																																	}
																																}
																															}
																														}
																													}
																												}
																											}
																										}
																									}
																								}
																							}
																						}
																					}
																				}
																			}
																		}
																	}
																}
															}
														}
													}
												}
											}
										}
									}
								}
							}
						}
					}
				}
			}
			//std::cout << "最大容量为： " << max_EC << std::endl;
			if (max_EC < embedding_capacity.size())
			{
				std::cout << "容量不够！" << std::endl;
				flag = true;
				break;
				//return EXIT_FAILURE;
			}

			// 计算偏移量,3位
			std::vector<int> b_offset;
			for (int i = 0; i < histograms; i++)
			{
				b_offset.push_back(b_opt[i] - (d_opt[i] - 1));
			}
			int loc_count = 0;
			std::vector<int> location_map(scheme.derive_location_map(d_max, layer, loc_count));
			std::vector<unsigned char> bit_sequence(scheme.serialization(location_map));
			// 压缩后的位置图，经过压缩后，位置图的所有数据保存在了unsigned char类型里面，每个unsigned char里8位都有数据，8位
			std::vector<unsigned char> compressed_seq(scheme.compression(bit_sequence, location_map.size()));
			//std::vector<unsigned char> compressed_seq(scheme.compression(bit_sequence));
			//std::cout << "压缩率为： " << scheme.compression_ratio(bit_sequence, compressed_seq) << std::endl;
			//std::cout << "压缩后的位置图大小为：" << compressed_seq.size() * 8 << std::endl;
			//std::cout << "位置图中1的总数为：" << loc_count << std::endl;
			//std::cout << "图像的行数为：" << original_img.rows << "  " << "图像的列数为：" << original_img.cols << std::endl;

			size_t total_bits = compressed_seq.size() * 8 + intervals.size() * 12 + d_opt.size() * 3 + b_offset.size() * 3 + 3 + 18;
			if (total_bits > 1024)
			{
				// 超出预留空间个数

			}


			int row = Y.rows;
			int col = Y.cols;
			int real_row = row - 2;
			int real_col = col - 2;

			std::vector<int> LSB_of_pixels;
			std::vector<cv::Point> location_of_substitute;
			if (layer == 0)
			{
				int count = 1;
				for (int y = real_row; y < row; ++y)
				{
					for (int x = 0; x < real_col; ++x)
					{
						if (count > total_bits)
							break;

						LSB_of_pixels.push_back(scheme.get_LSB(y, x));
						location_of_substitute.push_back(cv::Point(x, y));
						count++;
					}
					if (count > total_bits)
						break;
				}
			}
			else
			{
				int count = 1;
				for (int x = real_col; x < col; ++x)
				{
					for (int y = 0; y < real_row; ++y)
					{
						if (count > total_bits)
							break;

						LSB_of_pixels.push_back(scheme.get_LSB(y, x));
						location_of_substitute.push_back(cv::Point(x, y));
						count++;
					}
					if (count > total_bits)
						break;
				}
			}
			// 对应位置像素点的LSB追加到_bits末尾，作为有效载荷的一部分
			for (const int x : LSB_of_pixels)
			{
				embedding_capacity.push(x);
			}


			bool embed_complete_flag = false;
			// 最后一个像素点的索引,18位
			int N_end = 0;
			for (int y = 1; y < real_row; y++)
			{
				for (int x = 1; x < real_col; x++)
				{
					if (embedding_capacity.empty())
					{
						// 当前层的载荷已经为空
						embed_complete_flag = true;
						break;
					}
					if ((y + x) % 2 != layer)
					{
						continue;
					}
					// Ou的方案已经将可能溢出的像素转换为安全的值，不用像Hou的方案那样避开可能溢出的像素
					/*if (original_img.at<uchar>(y, x) > 255 - d_max || original_img.at<uchar>(y, x) < d_max)
					{
						continue;
					}*/

					// 执行嵌入
					int bit = embedding_capacity.front();
					int embed_flag = scheme.embed_data(y, x, bit, intervals, d_opt, b_offset, upper_bound);
					if (embed_flag == -1)
					{
						std::cerr << "嵌入失败：y=" << y << ", x=" << x << ", bit=" << bit << std::endl;
						return EXIT_FAILURE;
					}
					if (embed_flag == 1)
					{
						// 当前访问像素为以下三种情形之一：
						// 1、扩展仓位处于∞，不能嵌入数据
						// 2、处于中间不变仓位，没有嵌入数据
						// 3、处于最外两侧移位的仓位，保证可逆性，没有嵌入数据
						N_end++;
						continue;
					}

					embedding_capacity.pop();
					N_end++;
				}
				if (embed_complete_flag)
				{
					break;
				}
			}

			// 提取各辅助参数对应个比特位到std::vector<int> _aux中
			scheme.EXTRACT_LSB(N_end, 18);
			for (int i = 0; i < intervals.size(); i++)
			{
				scheme.EXTRACT_LSB(intervals[i], 12);
			}
			for (int i = 0; i < d_opt.size(); i++)
			{
				scheme.EXTRACT_LSB(d_opt[i], 3);
			}
			for (int i = 0; i < b_offset.size(); i++)
			{
				scheme.EXTRACT_LSB(b_offset[i], 3);
			}
			for (int i = 0; i < compressed_seq.size(); i++)
			{
				scheme.EXTRACT_LSB(compressed_seq[i], 8);
			}
			scheme.EXTRACT_LSB(d_max, 3);

			// LSB替换为辅助信息
			scheme.substitute_LSB(location_of_substitute);
			

			// 清理上一层所生成的直方图和辅助信息
			scheme.reset_histograms();
			scheme.reset_aux();
		}
		if (flag) break;

		// 1) 取出嵌入后的 Y（确保是 CV_8UC1）
		cv::Mat Y_stego = scheme.get_img();
		CV_Assert(Y_stego.type() == CV_8UC1);
		CV_Assert(Y_stego.size() == ch[0].size());

		// 2) 回写到 YCrCb 的 Y 通道
		std::vector<cv::Mat> ch_merge = { Y_stego, ch[1], ch[2] };  // [Y, Cr, Cb]
		cv::Mat ycrcb_stego;
		cv::merge(ch_merge, ycrcb_stego);

		// 3) YCrCb -> BGR，得到彩色嵌入图
		cv::Mat stego_BGRimg;
		cv::cvtColor(ycrcb_stego, stego_BGRimg, cv::COLOR_YCrCb2BGR);

		// 4) 在 BGR 空间计算 PSNR（与原始彩色图比较）
		double psnr = cv::PSNR(original_BGRimg, stego_BGRimg);

		std::cout << "PSNR = " << psnr << " dB\n";
		ec_psnr.push_back(cv::Point2d(payload, psnr));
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