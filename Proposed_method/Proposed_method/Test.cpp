#include"Proposed_method.h"

int main()
{
	std::string img_path = "D:\\Thesis_picture\\Peppers_color.tiff";
	cv::Mat original_img = cv::imread(img_path, cv::IMREAD_COLOR);
	if (original_img.empty())
	{
		std::cerr << "Error! Unable to read the image!" << std::endl;
		return EXIT_FAILURE;
	}

	// 亮度阈值间隔
	enum Brightness_threshold_interval
	{
		interval0 = 48,
		interval1 = 94,
		interval2 = 145,
		interval3 = 198,
		infinity = 255
	};
	std::vector<int> intervals;
	intervals.push_back(interval0);
	intervals.push_back(interval1);
	intervals.push_back(interval2);
	intervals.push_back(interval3);
	intervals.push_back(infinity);

	// 选用预测器：MED、RP
	enum num_of_predictor
	{
		num1 = 1,
		num2 = 2,
		num3 = 3,
		num4 = 4,
		num5 = 5,
		num6 = 6
	};
	//std::vector<std::size_t> Encoding_predictor;
	//for (int i = 1; i <= num6; ++i)
	//{
	//	std::size_t mask = -1;
	//	mask--;
	//	std::size_t p = (0x01 << i) - 1;
	//	if (i == num6)
	//	{
	//		Encoding_predictor.push_back(p);
	//		continue;
	//	}
	//		
	//	std::size_t coding = p & mask;
	//	Encoding_predictor.push_back(coding);
	//}

	enum range
	{
		r1 = 1,
		r2 = 2,
		r3 = 3,
		r4 = 4,
		r5 = 5
	};
	
	std::vector<cv::Point2d> ec_psnr;
	for (int payload = 10000; payload <= 50000; payload += 10000)
	{
		RDH_wang scheme(original_img, payload);

		scheme.generate_random_bits();

		double max_psnr = 0.0;
		std::vector<int> coes(num6, 0);
		for (coes[0] = -r2; coes[0] <= r2; ++coes[0])
		{
			for (coes[1] = -r2; coes[1] <= r2; ++coes[1])
			{
				if (coes[0] + coes[1] != 1) continue;
				 std::cout << "--------------" << "系数：" << coes[0] << "," << coes[1] << "--------------" << std::endl;
				/*int s = std::accumulate(coes.begin(), coes.end(), 0);
				if (s != 1) continue;*/

				 bool capacity_flag = false;

				std::array<double, 3> p = { 0.635, 0.123, 0.242 }; // B, G, R
				scheme.allocate_payload(p);

				for (int ch = 0; ch < original_img.channels(); ++ch)
				{
					std::cout << "通道：" << ch << std::endl;
					for (int layer = 0; layer < 2; ++layer)
					{
						std::cout << "层数：" << layer << std::endl;


						int count_loc = 0;
						std::vector<int> location_map(scheme.derive_location_map(ch, layer, count_loc));
						std::vector<unsigned char> sequence(scheme.PACK_BIT(location_map, 1));
						std::vector<unsigned char> compressed_seq(scheme.compression(sequence, location_map.size())); // 压缩后的位置图，位宽：S_CLM
						//std::cout << "位置图的压缩率为：" << scheme.compression_ratio(sequence, compressed_seq) << std::endl;
						std::cout << "压缩后的位置图大小为：" << compressed_seq.size() << std::endl;
						std::cout << "位置图中1的总数为：" << count_loc << std::endl;

						scheme.derive_histogram(ch, layer, coes);

						int max_count = 0;
						for (int i = 0; i < 8; ++i)
						{
							int count = scheme.estimate_the_conflict(ch, layer, i, intervals, coes);
							if (max_count < count) max_count = count;
							std::cout << count << std::endl;
						}
						
						//auto worst_conf = scheme.precompute_max_conflict_per_b_strict(ch, layer, intervals, coes);

						// 记录优化函数值的变量初始化为最大值
						double minimize = std::numeric_limits<double>::max();
						// 记录当前嵌入量下的最佳扩展仓，4位
						int a_opt = 0;
						int b_opt = 0;
						// 取出当前层的载荷，即总载荷的一半
						std::queue<int> embed_capacity;
						scheme.extract_half_capacity(embed_capacity, ch, layer);
						int max_EC = 0;
						for (int a = -8; a < 0; ++a)
						{	
							for (int b = 0; b < 8; ++b)
							{
								std::size_t EC = scheme.embedding_capacity(a, b);
								if (EC > max_EC) max_EC = EC;
								
								// 因为阈值图的导出依赖最佳扩展仓，而扩展仓的选择又依赖容量，容量就必须包含阈值图的大小，这形成了循环依赖。于是，只能提前为阈值图预分配一定的容量：1024
								// 这里不再预估，而是设置了最大需求量。因为阈值间隔是已知的、提前已经协定好了的。所以先找出各个阈值前的可能冲突的像素数的最大值，以这个值为估计。那么在嵌入的时候应该就可以不用再进行容量判定了。
								if (EC < embed_capacity.size() + 100 + compressed_seq.size() * 8 + max_count) continue;
								if (EC == 0) continue; // 不能进行除零操作

								double ED = scheme.embedding_distortion(a, b, scheme.get_last_idx_in_layer(layer));
								double tmp = static_cast<double>(scheme.get_last_embedded_idx(a, b)) / static_cast<double>(EC) * ED;

								if (tmp < minimize)
								{
									minimize = tmp;
									a_opt = a;
									b_opt = b;
								}
							}
						}
						if (max_EC < (embed_capacity.size() + 118 + compressed_seq.size() * 8 + 1024))
						{
							// std::cout << "对于所估的载荷需求,最大容量都不够了！" << std::endl;
							capacity_flag = true;
							scheme.reset_histogram();
							break;
						}


						// 先根据导出的最优参数执行嵌入，嵌入的时候，需要参考亮度阈值
						bool brightness_flag = false;
						for (int i = 0; i < intervals.size(); ++i)
						{
							// 回滚时需重置新的安全图像（即255变为254,0变为1）
							if (brightness_flag == false)
							{
								location_map = scheme.derive_location_map(ch, layer, count_loc);
							}


								
							// 生成阈值图，记录原始值等于亮度阈值且其预测误差满足条件：e>b的像素的索引
							std::vector<uint8_t> Threshold_map(scheme.derive_brightness_t_map(ch, layer, intervals[i], b_opt, coes));
							/*std::vector<unsigned char> brightness_th_seq(scheme.PACK_BIT(brightness_t_map, 1));
							std::vector<unsigned char> compressed_b_t_s(scheme.compression(brightness_th_seq));
							std::cout << "阈值图的压缩率为：" << scheme.compression_ratio(brightness_th_seq, compressed_b_t_s) << std::endl;*/
							//std::cout << "阈值图的大小为：" << Threshold_map.size() << std::endl;

							// 经过验证（实际运行代码的输出），阈值图经过zlib“压缩后”，竟然比原来还大。可能是阈值图不是很稀疏，不适合压缩。于是取消对阈值图的压缩。





							std::size_t c = scheme.get_bin_frequency(a_opt) + scheme.get_bin_frequency(b_opt);
							// 计算所有辅助信息的总大小（比特个数）:S_aux/18位，N_end/18位，a_opt、b_opt/2*4位，亮度阈值8位，预测器/20位，系数/3*6位，S_CLM/10位，压缩后的位置图/S_CLM位，阈值图大小S_CBM/估计为18位，阈值图/Threshold_map.size()位
							std::size_t aux_bits = static_cast<std::size_t>(18 + 18 + 2 * 4 + 8 + 20 + 3 * 6 + 10 + compressed_seq.size() * 8 + 18 + Threshold_map.size());

							std::cout << "最大容量为： " << max_EC << std::endl;
							//std::cout << "阈值为：" << intervals[i] << "对应这个值且满足e>b的像素个数为" << scheme.get_pixel_count(intervals[i], ch, layer, b_opt, coes) << std::endl;
							std::cout << "阈值图大小为：" << Threshold_map.size() << std::endl;
							//std::cout << "最坏情况的大小为：" << worst_conf[b_opt] << std::endl;

							//std::cout << "压缩后的位置图大小为：" << compressed_seq.size() * 8 << std::endl;

							std::cout << "所需容量为：" << "载荷：" << embed_capacity.size() << " +" << "辅助信息：" << aux_bits << "=" << embed_capacity.size() + aux_bits << std::endl;
							//std::cout << "有效容量为：" << c << std::endl;
							if (c < (embed_capacity.size() + aux_bits))
							{
								// std::cout << "容量不够！" << std::endl;
								capacity_flag = true;
								scheme.reset_histogram();
								break;
							}



							int real_row = original_img.rows - 1;
							int real_col = original_img.cols - 1;

							// 最后一个像素点的索引,18位
							int N_end = 0;

							bool embed_complete_flag = false;
							// 将扫描图像坐标的y和x定义在外面，保存嵌入坐标的进度
							int y_current = 1;
							int x_current = 1;
							for (int y = 1; y < real_row; ++y)
							{
								for (int x = 1; x < real_col; ++x)
								{
									if (embed_capacity.empty())
									{
										// 当前层的载荷已经为空
										embed_complete_flag = true;
										break;
									}
									if (((y + x) & 0x01) != layer) continue;

									// 执行嵌入
									int bit = embed_capacity.front();
									int embed_flag = scheme.embed_data(y, x, bit, ch, a_opt, b_opt, coes, intervals[i],layer);
									if (embed_flag == -1)
									{
										std::cerr << "嵌入失败：y=" << y << ", x=" << x << ", bit=" << bit << std::endl;
										return EXIT_FAILURE;
									}
									if (embed_flag == 1)
									{
										// 当前访问像素为以下三种情形之一：
										// 1、处于中间不变仓位，没有嵌入数据，跳过当前像素
										// 2、处于最外两侧移位的仓位，保证可逆性，没有嵌入数据，跳过当前像素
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
							if (!embed_capacity.empty())
							{
								// std::cout << "嵌入载荷时容量不足，增大亮度阈值！" << std::endl;
								scheme.reset_work();
								scheme.reset_load_of_layer(embed_capacity);
								continue;
							}
							

							// 取出前S_aux个像素的LSB并放入LSB_of_pixels中，将这些数据追加到_bits末尾，作为有效载荷的一部分
							std::vector<int> LSB_of_pixels;
							// 记录被替换LSB的像素点的坐标
							std::vector<cv::Point> location_of_substitute;
							int count = 1;
							for (int y = 0; y < original_img.rows; y++)
							{
								for (int x = 0; x < original_img.cols; x++)
								{
									if (count > aux_bits) break;

									LSB_of_pixels.push_back(scheme.get_LSB(ch, y, x));
									location_of_substitute.push_back(cv::Point(x, y));
									count++;
								}
								if (count > aux_bits) break;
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
							for (int y = y_current; y < real_row; ++y)
							{
								int x0 = (y == y_current ? x_current : 1);
								for (int x = x0; x < real_col; ++x)
								{
									if (embed_capacity.empty())
									{
										// 当前层的载荷已经为空
										embed_complete_flag = true;
										break;
									}
									if (((y + x) & 0x01) != layer) continue;

									// 执行嵌入
									int bit = embed_capacity.front();
									int embed_flag = scheme.embed_data(y, x, bit, ch, a_opt, b_opt, coes, intervals[i],layer);
									if (embed_flag == -1)
									{
										std::cerr << "嵌入失败：y=" << y << ", x=" << x << ", bit=" << bit << std::endl;
										return EXIT_FAILURE;
									}
									if (embed_flag == 1)
									{
										// 当前访问像素为以下三种情形之一：
										// 1、处于中间不变仓位，没有嵌入数据，跳过当前像素
										// 2、处于最外两侧移位的仓位，保证可逆性，没有嵌入数据，跳过当前像素
										N_end++;
										continue;
									}
									embed_capacity.pop();
									N_end++;
								}
								if (embed_complete_flag) break;
							}
							if (!embed_capacity.empty())
							{
								// std:: cout << "追加LSB时容量不足，增大亮度阈值！" << std::endl;
								scheme.reset_work();
								scheme.reset_load_of_layer(embed_capacity);
								continue;
							}

							// std::cout << "嵌入完成！！" << std::endl;



							// 提取各辅助参数对应个比特位到私有成员变量std::vector<int> _aux;中
							// 辅助信息总大小，位宽为：18
							scheme.EXTRACT_BIT(aux_bits, 18);
							// 当前层最后一个嵌入像素的索引,位宽为：18
							scheme.EXTRACT_BIT(N_end, 18);
							// a_opt,位宽：4位
							scheme.EXTRACT_BIT(a_opt, 4);
							// b_opt,位宽：4位
							scheme.EXTRACT_BIT(b_opt, 4);
							// 亮度阈值间隔，位宽：8位
							scheme.EXTRACT_BIT(intervals[i], 8);
							// MED，位宽：1位，RP，位宽：2位，其他为0
							/*for (int i = 1; i <= num6; ++i)
							{
								if (i == num6)
								{
									scheme.EXTRACT_BIT(Encoding_predictor[i], 5);
									continue;
								}
								scheme.EXTRACT_BIT(Encoding_predictor[i], i);
							}*/
							// 11111011110111011010 从低位到高位
							scheme.EXTRACT_BIT(0, 1);
							scheme.EXTRACT_BIT(01, 2);
							scheme.EXTRACT_BIT(011, 3);
							scheme.EXTRACT_BIT(0111, 4);
							scheme.EXTRACT_BIT(01111, 5);
							scheme.EXTRACT_BIT(11111, 5);
							// 系数，位宽：20位
							for (const auto& x : coes)
							{
								scheme.EXTRACT_BIT(x, 3);
							}
							// S_CLM，位宽：10位
							std::size_t S_CLM = compressed_seq.size() * 8;
							scheme.EXTRACT_BIT(S_CLM, 10);
							// 压缩后的位置图，位宽：8位
							for (const auto& x : compressed_seq)
							{
								scheme.EXTRACT_BIT(x, 8);
							}
							// S_CBM，位宽：18位
							std::size_t S_CBM = Threshold_map.size();
							scheme.EXTRACT_BIT(S_CBM, 18);
							// 阈值图，位宽8位
							for (const auto& x : Threshold_map)
							{
								scheme.EXTRACT_BIT(x, 1);
							}

							// 前S_aux个像素的LSB替换为辅助信息
							scheme.substitute_LSB(ch, location_of_substitute);


							brightness_flag = true;
							break;
						}
						if (capacity_flag)
						{
							break;
						}
						// 清理当前的辅助信息
						scheme.reset_aux();
						// 清理上一层所生成的直方图
						scheme.reset_histogram();
					}
					if (capacity_flag)
					{
						break;
					}
				}
				if (capacity_flag)
				{
					// 刷新图像副本和数据副本
					scheme.reset_work();
					scheme.reset_bits();
					continue;
				}

				// 记录psnr
				double psnr = cv::PSNR(original_img, scheme.get_img());
				if (max_psnr < psnr) max_psnr = psnr;
				

				// 刷新图像副本和数据副本
				scheme.reset_work();
				scheme.reset_bits();
			}
		}
		std::cout << "max_psnr = " << max_psnr << std::endl;
		ec_psnr.push_back(cv::Point2d(payload, max_psnr));
		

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

	outFile << std::fixed << std::setprecision(2);
	outFile << "Embedded bitsm,PSNR\n";
	for (const auto& pt : ec_psnr) {
		outFile << pt.x << "," << pt.y << "\n";
	}
	outFile.close();

	std::cout << "CSV 已保存至： " << out_path << std::endl;



	return EXIT_SUCCESS;
}