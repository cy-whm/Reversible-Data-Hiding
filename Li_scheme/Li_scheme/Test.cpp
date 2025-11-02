#include"Li_scheme.h"

int main()
{
	std::string img_path = "D:\\Thesis_picture\\coast_cropped.png";
	cv::Mat original_img = cv::imread(img_path, cv::IMREAD_GRAYSCALE); // 读取形式：0，1，-1
	if (original_img.empty())
	{
		std::cout << "读取文件失败！" << std::endl;
		return EXIT_FAILURE;
	}
	
	enum num_of_interval
	{
		interval_0 = 0,
		interval_1 = 4,
		interval_2 = 8,
		interval_3 = 12,
		interval_4 = 15
	};

	std::vector<cv::Point2d> ec_psnr;
	for (int payload = 10000; payload <= 50000; payload += 1000)
	{
		int histograms = 16; // 生成直方图的个数

		RDH_li scheme(original_img, payload, histograms);
		scheme.generate_random_bits();

		bool flag = false;
		for (int layer = 0; layer < 2; layer++)
		{
			// 导出位置图并压缩位置图，同时记录存在溢出风险的像素的索引和转换其值为安全的值
			std::vector<int> location_map(scheme.derive_location_map(layer));
			std::vector<unsigned char> sequence(scheme.PACK_BIT(location_map, 1));
			// 压缩后的位置图，8为
			std::vector<unsigned char> compressed_seq(scheme.compression(sequence, location_map.size()));
			// std::cout << "压缩率为：" << scheme.compression_ratio(sequence, compressed_seq) << std::endl;

			// 划分阈值间隔并导出多直方图，阈值间隔，10位
			std::vector<int> intervals(scheme.divide_threshold_intervals(layer));
			scheme.derive_multiple_histograms(layer, intervals);
			/*std::cout << "多直方图中总的预测误差个数为：" << scheme.count_all_histograms() << std::endl;
			return 0;*/
			
			std::vector<int> b(histograms);
			// 记录优化函数值的变量初始化为最大值
			double minimize = std::numeric_limits<double>::max();
			// 记录当前嵌入量下，每个子直方图最佳扩展仓，4位
			std::vector<int> b_opt;
			// 取出当前层的载荷，即总载荷的一半
			std::queue<int> embed_capacity;
			scheme.extract_half_capacity(embed_capacity, layer);
			// 确定上限
			int upper_bound = 5;
			int max_EC = 0;
			for (b[0] = 0; b[0] <= upper_bound; b[0]++) {
				if (b[0] == upper_bound) b[1] = upper_bound;
				else b[1] = b[0];
				for (; b[1] <= upper_bound; b[1]++) {
					if (b[1] == upper_bound) b[2] = upper_bound;
					else b[2] = b[1];
					for (; b[2] <= upper_bound; b[2]++) {
						if (b[2] == upper_bound) b[3] = upper_bound;
						else b[3] = b[2];
						for (; b[3] <= upper_bound; b[3]++) {
							if (b[3] == upper_bound) b[4] = upper_bound;
							else b[4] = b[3];
							for (; b[4] <= upper_bound; b[4]++) {
								if (b[4] == upper_bound) b[5] = upper_bound;
								else b[5] = b[4];
								for (; b[5] <= upper_bound; b[5]++) {
									if (b[5] == upper_bound) b[6] = upper_bound;
									else b[6] = b[5];
									for (; b[6] <= upper_bound; b[6]++) {
										if (b[6] == upper_bound) b[7] = upper_bound;
										else b[7] = b[6];
										for (; b[7] <= upper_bound; b[7]++) {
											if (b[7] == upper_bound) b[8] = upper_bound;
											else b[8] = b[7];
											for (; b[8] <= upper_bound; b[8]++) {
												if (b[8] == upper_bound) b[9] = upper_bound;
												else b[9] = b[8];
												for (; b[9] <= upper_bound; b[9]++) {
													if (b[9] == upper_bound) b[10] = upper_bound;
													else b[10] = b[9];
													for (; b[10] <= upper_bound; b[10]++) {
														if (b[10] == upper_bound) b[11] = upper_bound;
														else b[11] = b[10];
														for (; b[11] <= upper_bound; b[11]++) {
															if (b[11] == upper_bound) b[12] = upper_bound;
															else b[12] = b[11];
															for (; b[12] <= upper_bound; b[12]++) {
																if (b[12] == upper_bound) b[13] = upper_bound;
																else b[13] = b[12];
																for (; b[13] <= upper_bound; b[13]++) {
																	if (b[13] == upper_bound) b[14] = upper_bound;
																	else b[14] = b[13];
																	for (; b[14] <= upper_bound; b[14]++) {
																		if (b[14] == upper_bound) b[15] = upper_bound;
																		else b[15] = b[14];
																		for (; b[15] <= upper_bound; b[15]++) {
																			int EC = scheme.calculate_capacity(b, upper_bound);
																			if (EC > max_EC)
																			{
																				max_EC = EC;
																			}
																			if (EC < embed_capacity.size())
																			{
																				continue;
																			}
																			int ED = scheme.calculate_distortion(b, upper_bound);
																			if (EC == 0)
																			{
																				// EC为0，不能进行除零操作
																				continue;
																			}
																			double tmp = static_cast<double>(ED) / static_cast<double>(EC);
																			if (tmp < minimize)
																			{
																				minimize = tmp;
																				b_opt = b;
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
			// 计算所有辅助信息的总大小（比特个数）
			size_t aux_bits = static_cast<size_t>(b_opt.size() * 4 + intervals.size() * 10 + compressed_seq.size() * 8 + 18 + 18 + 10);
			//std::cout << "最大容量为： " << max_EC << std::endl;
			
			if (max_EC < embed_capacity.size())
			{
				std::cout << "容量不够！" << std::endl;
				flag = true;
				break;
				//return EXIT_FAILURE;
			}
			

			// 先根据导出的最优参数执行嵌入
			int row = original_img.rows;
			int col = original_img.cols;
			int real_row = row - 2;
			int real_col = col - 2;

			bool embed_complete_flag = false;
			// 最后一个像素点的索引,18位
			int N_end = 0;
			// 将扫描图像坐标的y和x定义在外面，保存嵌入坐标的进度
			int y_current = 1;
			int x_current = 1;
			for (int y = 1; y < real_row; y++)
			{
				for (int x = 1; x < real_col; x++)
				{
					if (embed_capacity.empty())
					{
						// 当前层的载荷已经为空
						embed_complete_flag = true;
						break;
					}
					if ((y + x) % 2 != layer)
					{
						continue;
					}
					// Li和Ou的方案已经将可能溢出的像素转换为安全的值，不用像Hou的方案那样避开可能溢出的像素
					/*if (original_img.at<uchar>(y, x) == 255 || original_img.at<uchar>(y, x) == 0)
					{
						continue;
					}*/


					// 执行嵌入
					int bit = embed_capacity.front();
					int embed_flag = scheme.embed_data(y, x, upper_bound, bit, intervals, b_opt);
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
					embed_capacity.pop();

					N_end++;

					x_current = x;
				}
				if (embed_complete_flag)
				{
					y_current = y;
					break;
				}
			}
			//std::cout << "最后一个像素的索引为：" << N_end << std::endl;


			// 取出前S_aux个像素的LSB并放入LSB_of_pixels中，将这些数据追加到_bits末尾，作为有效载荷的一部分
			std::vector<int> LSB_of_pixels;
			// 记录被替换LSB的像素点的坐标
			std::vector<cv::Point> location_of_substitute;
			int count = 1;
			for (int y = 0; y < row; y++)
			{
				for (int x = 0; x < col; x++)
				{
					if (count > aux_bits)
						break;

					LSB_of_pixels.push_back(scheme.get_LSB(y, x));
					location_of_substitute.push_back(cv::Point(x, y));
					count++;
				}
				if (count > aux_bits)
					break;
			}
			// 将提取的LSB数据放入embed_capacity中
			for (const int x : LSB_of_pixels)
			{
				embed_capacity.push(x);
			}
			// 再次执行嵌入，将提取的LSB追加嵌入到载荷的末尾
			x_current++;
			// 当前处于有边界
			if (x_current >= real_col)
			{
				y_current++;
				// 当前处于下边界
				if (y_current >= real_row)
				{
					std::cerr << "像素已耗尽！" << std::endl;
					return EXIT_FAILURE;
				}
				x_current = 1;
			}
			embed_complete_flag = false;
			for (int y = y_current; y < real_row; y++)
			{
				int x0 = (y == y_current ? x_current : 1);
				for (int x = x0; x < real_col; x++)
				{
					if (embed_capacity.empty())
					{
						// 当前层的载荷已经为空
						embed_complete_flag = true;
						break;
					}
					if ((y + x) % 2 != layer)
					{
						continue;
					}

					// 执行嵌入
					int bit = embed_capacity.front();
					int embed_flag = scheme.embed_data(y, x, upper_bound, bit, intervals, b_opt);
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
					embed_capacity.pop();

					N_end++;
				}
				if (embed_complete_flag)
				{
					break;
				}
			}


			// 提取各辅助参数对应个比特位到私有成员变量std::vector<int> _aux;中
			// 辅助信息总大小，位宽为：18
			scheme.EXTRACT_BIT(aux_bits, 18);
			// 当前层最后一个嵌入像素的索引,位宽为：18
			scheme.EXTRACT_BIT(N_end, 18);
			for (const auto& x : intervals)
			{
				// 复杂度阈值间隔，每个位宽：10
				scheme.EXTRACT_BIT(x, 10);
			}
			for (const auto& x : b_opt)
			{
				// 最佳扩展仓，每个位宽：4
				scheme.EXTRACT_BIT(x, 4);
			}
			// 压缩后位置图的大小S_CLM，位宽:10
			int S_CLM = compressed_seq.size() * 8;
			scheme.EXTRACT_BIT(S_CLM, 10);
			for (const auto& x : compressed_seq)
			{
				// 位置图的位宽为：1
				scheme.EXTRACT_BIT(x, 8);
			}

			// 前S_aux个像素的LSB替换为辅助信息
			if (!scheme.substitute_LSB(location_of_substitute))
			{
				std::cerr << "替换失败：辅助信息比特个数与待替换像素点个数不一致或包含非二进制值！" << std::endl;
				return EXIT_FAILURE;
			}


			// 清理上一层所生成的直方图和辅助信息
			scheme.reset_histograms();
			scheme.reset_aux();
		}
		if (flag) break;

		double psnr = cv::PSNR(original_img, scheme.get_img());
		std::cout << "psnr = " << psnr << std::endl;
		ec_psnr.push_back(cv::Point2d(payload, psnr));
	}

	fs::path in_path(img_path);
	// 必须能取到“文件名（无扩展）”
	if (!in_path.has_stem()) 
	{
		std::cerr << "错误：无法从路径中解析文件名（无扩展）。" << std::endl;
		return -1;
	}

	// 目标目录：项目目录（当前工作目录）
	fs::path out_dir = fs::current_path();     // 若要和图片同目录：用 in_path.parent_path()
	fs::path out_path = out_dir / (in_path.stem().string() + ".csv");


	std::ofstream outFile(out_path.string());
	if (!outFile.is_open()) 
	{
		std::cerr << "文件打开失败： " << out_path << std::endl;
		return EXIT_FAILURE;
	}

	outFile << std::fixed << std::setprecision(4);
	outFile << "Embedded bitsm,PSNR\n";
	for (const auto& pt : ec_psnr) {
		outFile << pt.x << "," << pt.y << "\n";
	}
	outFile.close();

	std::cout << "CSV 已保存至： " << out_path << std::endl;

	return EXIT_SUCCESS;
}