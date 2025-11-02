#include"Proposed_method.h"

#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include <array>
#include <vector>
#include <cstdint>
#include <stdexcept>

// 按 LSB-first 把字节流拆成逐位 0/1；只取 valid_bits 个有效位
static std::vector<unsigned char>
unpackBitsLSB(const std::vector<unsigned char>& bytes, size_t valid_bits) {
	std::vector<unsigned char> bits;
	bits.reserve(valid_bits);
	size_t produced = 0;
	for (unsigned char byte : bytes) {
		for (int bitpos = 0; bitpos < 8 && produced < valid_bits; ++bitpos) {
			bits.push_back((byte >> bitpos) & 0x01u);  // LSB first
			++produced;
		}
		if (produced >= valid_bits) break;
	}
	return bits;
}




void RDH_wang::generate_random_bits()
{
	std::mt19937 gen{ std::random_device{}() };
	std::bernoulli_distribution dist(0.5);

	std::queue<int> empty;
	std::swap(_bits_master, empty); // 清空
	for (int i = 0; i < _payload; ++i)
		_bits_master.push(dist(gen) ? 1 : 0);

	reset_bits();
}

void RDH_wang::allocate_payload(const std::array<double, 3>& p)
{
	CV_Assert(!_bits.empty());
//#if !defined(NDEBUG)
//	for (const auto& q : _load) CV_Assert(q.empty());
//#endif
	CV_Assert(_bits.size() == _payload);
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(p[0] >= 0 && p[1] >= 0 && p[2] >= 0);
	double sum = p[0] + p[1] + p[2];
	CV_Assert(std::abs(sum - 1.0) < 1e-6);

	// 清空上一轮的通道载荷
	for (auto& q : _load) { std::queue<int> empty; std::swap(q, empty); }

	// 以当前 _bits 的实际规模为总量
	const std::size_t total = _bits.size();
	if (total == 0) return;

	// 计算每个通道的目标数（前两通道上取整，末通道吃余量）
	std::size_t c0 = std::min(total,
		static_cast<std::size_t>(std::ceil(p[0] * static_cast<double>(total))));
	std::size_t c1 = std::min(total - c0,
		static_cast<std::size_t>(std::ceil(p[1] * static_cast<double>(total))));
	std::size_t c2 = total - c0 - c1; // 剩余全部给第 3 个通道

	auto take = [&](std::size_t n, int ch) {
		while (n-- && !_bits.empty()) {
			_load[ch].push(_bits.front());
			_bits.pop();
		}
		};

	take(c0, 0); // B
	take(c1, 1); // G
	take(c2, 2); // R

	const std::size_t s0 = _load[0].size();
	const std::size_t s1 = _load[1].size();
	const std::size_t s2 = _load[2].size();
	const std::size_t total_check = s0 + s1 + s2;

	CV_Assert(total_check == static_cast<std::size_t>(_payload));
}

std::vector<int> RDH_wang::derive_location_map(int channel, int layer, int& count)
{
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= channel && channel < _img.channels());
	CV_Assert(layer == 0 || layer == 1);

	int real_row = _img.rows - 1;
	int real_col = _img.cols - 1;

	std::vector<int> location_map;
	location_map.reserve(((real_row - 2) * (real_col - 2) + 1) / 2); // 估个上界，减少realloc

	for (int y = 1; y < real_row; ++y)
	{
		for (int x = 1; x < real_col; ++x)
		{
			if ((y + x) % 2 != layer)
			{
				continue;
			}

			uchar& v = _img.at<cv::Vec3b>(y, x)[channel];
			if (v == 255) { v = 254; location_map.push_back(1); count++; }
			else if (v == 0) { v = 1; location_map.push_back(1); count++; }
			else { location_map.push_back(0); }
		}
	}

	return location_map;
}

std::vector<unsigned char> RDH_wang::compression(const std::vector<unsigned char>& input, size_t valid_bits)
{
	if (valid_bits == 0) return {};
	if (valid_bits > input.size() * 8ULL)
		throw std::invalid_argument("compression(): valid_bits exceeds input bit length");

	// 1) 把打包好的字节流按 LSB-first 拆成逐位 0/1
	std::vector<unsigned char> bits = unpackBitsLSB(input, valid_bits);

	// 2) 用字符串流承接字节，再包一层 BitOutputStream
	std::ostringstream oss(std::ios::binary);
	BitOutputStream bout(oss);

	// 3) 32-bit 精度算术编码器（Nayuki）
	ArithmeticEncoder encoder(32, bout);

	// 二元自适应频率表，起始 {1,1} 做平滑
	std::vector<std::uint32_t> init = { 1u, 1u };
	SimpleFrequencyTable freqs(init);

	// 频率总和过大时做缩放，保持 > 0
	auto renorm = [&freqs]() {
		const std::uint32_t TH = (1u << 15);
		if (freqs.getTotal() >= TH) {
			for (int s = 0; s < 2; ++s) {
				std::uint32_t f = freqs.get(s);
				std::uint32_t nf = (f >> 1);
				if (nf == 0) nf = 1;
				freqs.set(s, nf);
			}
		}
		};

	// 4) 逐位写入（符号取 0/1）
	for (unsigned char b : bits) {
		encoder.write(freqs, static_cast<int>(b));
		freqs.increment(static_cast<int>(b));
		renorm();
	}

	// 5) 收尾并取出压缩字节
	encoder.finish();
	bout.finish();

	const std::string payload = oss.str();
	return std::vector<unsigned char>(payload.begin(), payload.end());
}

std::vector<unsigned char> RDH_wang::compression(const std::vector<unsigned char>& input)
{
	uLongf compressed_size = compressBound(input.size());
	std::vector<unsigned char> compressed_buffer(compressed_size);

	if (compress(reinterpret_cast<Bytef*>(compressed_buffer.data()), &compressed_size, reinterpret_cast<const Bytef*>(input.data()), input.size()) != Z_OK)
	{
		throw std::runtime_error("compressiom failed! ");
	}
	compressed_buffer.resize(compressed_size);

	return compressed_buffer;
}

double RDH_wang::compression_ratio(const std::vector<unsigned char>& sequence, const std::vector<unsigned char>& compressed_seq)
{
	return sequence.size() > 0 ? (1.0 - static_cast<double>(compressed_seq.size()) / sequence.size()) * 100.0 : 0.0;
}

int RDH_wang::calculate_prediction_error(int ch, int row, int col, const std::vector<int>& coes)
{
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= ch && ch < _img.channels());
	CV_Assert(1 <= row && row < _img.rows - 1);
	CV_Assert(1 <= col && col < _img.cols - 1);

	const int cur = _img.at<cv::Vec3b>(row, col)[ch];
	const int U = _img.at<cv::Vec3b>(row - 1, col)[ch];
	const int L = _img.at<cv::Vec3b>(row, col - 1)[ch];
	const int D = _img.at<cv::Vec3b>(row + 1, col)[ch];
	const int R = _img.at<cv::Vec3b>(row, col + 1)[ch];
	const int RD = _img.at<cv::Vec3b>(row + 1, col + 1)[ch];

	std::vector<int> preds;
	preds.reserve(coes.size());
	
	// MED （改变了上下文像素的模式,方便从左上到右下）
	int med = 0;
	if (RD >= std::max(D, R))		med = std::min(D, R);
	else if (RD <= std::min(D, R))	med = std::max(D, R);
	else								med = D + R - RD;
	preds.push_back(med);

	// Rhombus (四邻域平均，向下取整)
	int rh = (U + L + D + R) / 4;
	preds.push_back(rh);

	// other predictor
	// ...


	CV_Assert(coes.size() >= preds.size());
	int predicted_value = 0;
	for (size_t i = 0; i < preds.size(); ++i)
		predicted_value += coes[i] * preds[i];


	return cur - predicted_value;
}

void RDH_wang::derive_histogram(int ch, int layer, const std::vector<int>& coes)
{
	CV_Assert(!_img.empty());
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= ch && ch < _img.channels());
	CV_Assert(layer == 0 || layer == 1);

	const int real_row = _img.rows - 1;
	const int real_col = _img.cols - 1;
	if (real_row < 3 || real_col < 3) return;  // 没有可处理的内域

	std::size_t seq = 1;

	for (int y = 1; y < real_row; ++y)
	{
		for (int x = 1; x < real_col; ++x)
		{
			if ((y + x) % 2 != layer) continue;

			const int e = calculate_prediction_error(ch, y, x, coes);

			const std::size_t idx = seq++;

			// 更新直方图（key = 预测误差）
			auto& b = _hist[e];     // Bin{freq,last_idx},如果当前仓位不存在，则会创建一个对应的仓位
			++b.freq;
			b.last_idx = idx;       // 记录当前层内，仓元素“最后一次出现”的索引
		}
	}
}

std::size_t RDH_wang::get_bin_frequency(int key) const
{
	auto it = _hist.find(key);
	if (it == _hist.end()) 
	{
		std::cerr << "The bin does not exist!" << std::endl;
		return 0;  // 不存在就 0，直方图常见做法
	}
	return it->second.freq;
}

std::size_t RDH_wang::embedding_capacity(int a, int b) const
{
	if (a == b) return get_bin_frequency(a);      // 只查一次
	return get_bin_frequency(a) + get_bin_frequency(b);
}

std::size_t RDH_wang::get_last_embedded_idx(int a, int b) const
{
	auto get_last = [this](int k) -> std::size_t 
		{
		if (auto it = _hist.find(k); it != _hist.end())
			return it->second.last_idx;
		return 0;  // 不存在就按 0 处理（也可改成抛错/断言）
		};

	if (a == b) return get_last(a);          // 只查一次
	return std::max(get_last(a), get_last(b));
}

std::size_t RDH_wang::get_last_idx_in_layer(int layer) const
{
	CV_Assert(!_img.empty());
	CV_Assert(layer == 0 || layer == 1);

	const std::size_t inner_rows = static_cast<std::size_t>(_img.rows - 2);
	const std::size_t inner_cols = static_cast<std::size_t>(_img.cols - 2);
	if (inner_rows == 0 || inner_cols == 0) return 0; // 无可处理区域

	const std::size_t N = inner_rows * inner_cols;     // 内域像素总数
	// 从 (1,1) 开始遍历，(1+1) 为偶数 → 偶层(layer==0)拿到多出的那个
	const std::size_t count = N / 2 + static_cast<std::size_t>((N & 1u) && (layer == 0));

	return count;
}

double RDH_wang::embedding_distortion(int a, int b, std::size_t N) const
{
	if (N == 0) return 0.0;
	if (a > b) std::swap(a, b);

	// 统计 (a, b) 内的“未修改”像素数
	std::size_t unchanged = 0;
	for (int i = a + 1; i < b; ++i) { unchanged += get_bin_frequency(i); }

	return 1 - static_cast<double>(unchanged) / static_cast<double>(N);
}

int RDH_wang::get_next_bit(int ch)
{
	if (_load[ch].empty())
	{
		// 队列为空
		return -1;
	}

	int front_bit = _load[ch].front();
	_load[ch].pop();
	return front_bit;
}

void RDH_wang::extract_half_capacity(std::queue<int>& out, int ch, int layer)
{
	CV_Assert(!_load[ch].empty());
	CV_Assert(layer == 0 || layer == 1);

	if (layer == 0)
	{
		const std::size_t size = _load[ch].size();
		const std::size_t take = (size + 1) / 2;

		for (std::size_t i = 0; i < take && !_load[ch].empty(); ++i)
		{
			out.push(_load[ch].front());
			_load[ch].pop();
		}
		_load_of_layer_orig = out;

		return;
	}

	// layer == 1：把剩余全部取走
	while (!_load[ch].empty())
	{
		out.push(_load[ch].front());
		_load[ch].pop();
	}
	_load_of_layer_orig = out;
}

int RDH_wang::embed_data(int row, int col, int m, int ch, int a_opt, int b_opt, const std::vector<int>& coes, int interval, int layer)
{
	CV_Assert(!_img.empty());
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= ch && ch < _img.channels());
	CV_Assert(row >= 1 && row < _img.rows - 1 && col >= 1 && col < _img.cols - 1);
	CV_Assert(m == 0 || m == 1);

	const int cur = _img.at<cv::Vec3b>(row, col)[ch];
	const int e = calculate_prediction_error(ch, row, col, coes);

	// 当前像素的亮度（像素值）
	const int brightness = cur;
	// 当前像素的亮度超过阈值
	if (brightness >= interval)
	{
		return 1;
	}
	// 新增保护门：彻底排除不确定的边界像素
	if (brightness == interval - 1 && e == b_opt) {
		return 1;   // 不嵌入，不位移
	}

	// 1)当前处于最外两侧
	if (e < a_opt || e > b_opt)
	{
		const int new_val = cur + (e < 0 ? -1 : +1);
		CV_Assert(0 <= new_val && new_val <= 255);
		/*if (new_val > 255 || new_val < 0)
		{
			std::cout << "发生溢出情况！当前值：" << cur << "溢出值：" << new_val << std::endl;
			std::cout << "通道：" << ch << "层数：" << layer << "坐标：(" << row << "," << col << ")" << std::endl;
		}*/
		 //CV_Assert(0 <= new_val && new_val <= 255);
		_img.at<cv::Vec3b>(row, col)[ch] = static_cast<uchar>(new_val);
		return 1;
	}

	// 2)当前处于扩展仓
	if (e == a_opt || e == b_opt)
	{
		const int new_val = cur + ((e < 0) ? -m : +m);
		CV_Assert(0 <= new_val && new_val <= 255);
		_img.at<cv::Vec3b>(row, col)[ch] = static_cast<uchar>(new_val);
		return 0;
	}

	// 3)当前处于不变区域
	if (e > a_opt && e < b_opt)
	{
		return 1;
	}

	
	return -1;
}

int RDH_wang::get_LSB(int ch, int row, int col)
{
	CV_Assert(!_img.empty());
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= ch && ch < _img.channels());
	CV_Assert(row >= 0 && row < _img.rows && col >= 0 && col < _img.cols);

	uchar pixel = _img.at<cv::Vec3b>(row, col)[ch];

	return EXTRACT_LSB(pixel);
}

void RDH_wang::substitute_LSB(int ch, const std::vector<cv::Point>& locs)
{
	CV_Assert(!_img.empty() && _img.depth() == CV_8U);
	CV_Assert(locs.size() == _aux.size());
	CV_Assert(ch >= 0 && ch < _img.channels());


	for (int j = 0; j < locs.size(); j++)
	{
		cv::Point pt = locs[j];
		CV_Assert(0 <= pt.x && pt.x < _img.cols && 0 <= pt.y && pt.y < _img.rows);

		const uchar b = static_cast<uchar>(_aux[j] & 1u);   // 规范化为 0/1

		if (_img.channels() == 1) 
		{
			uchar& v = _img.at<uchar>(pt.y, pt.x);
			v = static_cast<uchar>((v & static_cast<uchar>(~1u)) | b);
		}
		else
		{
			cv::Vec3b& pix = _img.at<cv::Vec3b>(pt.y, pt.x);
			pix[ch] = static_cast<uchar>((pix[ch] & static_cast<uchar>(~1u)) | b);
		}
	}
}

void RDH_wang::reset_histogram()
{
	_hist = std::unordered_map<int, bin>();
}

void RDH_wang::reset_aux()
{
	_aux = std::vector<int>();
}

cv::Mat& RDH_wang::get_img()
{
	return _img;
}

std::vector<uint8_t> RDH_wang::derive_brightness_t_map(int ch, int layer, int brightness_t, int b_opt, const std::vector<int>& coes)
{
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= ch && ch < _img.channels());
	CV_Assert(layer == 0 || layer == 1);

	int real_row = _img.rows - 1;
	int real_col = _img.cols - 1;

	std::vector<uint8_t> brightness_t_map;

	for (int y = 1; y < real_row; ++y)
	{
		for (int x = 1; x < real_col; ++x)
		{
			if ((y + x) % 2 != layer) continue;

			const int e = calculate_prediction_error(ch, y, x, coes);
			uchar v = _img.at<cv::Vec3b>(y, x)[ch];

			const uchar brightness = static_cast<uchar>(brightness_t);
			if (v == brightness && e > b_opt) { brightness_t_map.push_back(1); }
			else if(v == brightness - 1 && e >= b_opt) { brightness_t_map.push_back(0); }
		}
	}

	return brightness_t_map;
}

//int RDH_wang::get_pixel_count(int val, int ch, int layer, int b_opt, const std::vector<int>& coes)
//{
//	int real_row = _img.rows - 1;
//	int real_col = _img.cols - 1;
//
//	int count = 0;
//	for (int y = 1; y < real_row; ++y)
//	{
//		for (int x = 1; x < real_col; ++x)
//		{
//			if ((y + x) % 2 != layer) continue;
//
//			const int e = calculate_prediction_error(ch, y, x, coes);
//			if (_img.at<cv::Vec3b>(y, x)[ch] == val && e > b_opt) ++count;
//		}
//	}
//
//	return count;
//}



std::size_t RDH_wang::estimate_the_conflict(int ch, int layer, int b, const std::vector<int>& intervals, const std::vector<int>& coes)
{
	CV_Assert(_img.type() == CV_8UC3);
	CV_Assert(0 <= ch && ch < _img.channels());
	CV_Assert(layer == 0 || layer == 1);

	int real_row = _img.rows - 1;
	int real_col = _img.cols - 1;

	std::size_t max_count = 0;
	for (int i = 0; i < intervals.size(); ++i)
	{
		std::size_t count = 0;
		for (int y = 1; y < real_row; ++y)
		{
			for (int x = 1; x < real_col; ++x)
			{
				if (((y + x) & 0x01) != layer) continue;

				const int cur = _img.at<cv::Vec3b>(y, x)[ch];
				const int e = calculate_prediction_error(ch, y, x, coes);

				if ((cur == intervals[i] || cur == intervals[i] - 1) && e > b) ++count;
			}
		}
		if (max_count < count) max_count = count;
	}

	return max_count;
}

//std::array<std::size_t, 8> RDH_wang::precompute_max_conflict_per_b_strict(int ch, int layer, const std::vector<int>& intervals, const std::vector<int>& coes)
//{
//	CV_Assert(_img.type() == CV_8UC3);
//	CV_Assert(0 <= ch && ch < _img.channels());
//	CV_Assert(layer == 0 || layer == 1);
//	CV_Assert(!intervals.empty());
//
//	const int rows = _img.rows - 1;
//	const int cols = _img.cols - 1;
//	const int K = static_cast<int>(intervals.size());
//
//	// cnt_beta[i][b]   : v==β_i   且 e>b 的计数（对每个 b 一份）
//	// cnt_bm1 [i][b]   : v==β_i-1 且 e>b 的计数（对每个 b 一份）
//	std::vector<std::array<std::size_t, 8>> cnt_beta(K), cnt_bm1(K);
//	for (int i = 0; i < K; ++i) { cnt_beta[i].fill(0); cnt_bm1[i].fill(0); }
//
//	// 值 -> β_i / (β_i-1) 的 O(1) 查表
//	std::array<int, 256> beta_idx; beta_idx.fill(-1);
//	std::array<int, 256> bm1_idx;  bm1_idx.fill(-1);
//	for (int i = 0; i < K; ++i) {
//		const int beta = intervals[i];
//		if (0 <= beta && beta <= 255) beta_idx[beta] = i;   // v == β_i
//		if (1 <= beta && beta - 1 <= 255) bm1_idx[beta - 1] = i;   // v == β_i-1
//	}
//
//	// 单次扫描，把 8 个 b 的计数同时累加出来（严格 e > b）
//	for (int y = 1; y < rows; ++y) {
//		for (int x = 1; x < cols; ++x) {
//			if (((y + x) & 1) != layer) continue;
//
//			const int v = _img.at<cv::Vec3b>(y, x)[ch];
//			const int e = calculate_prediction_error(ch, y, x, coes);
//
//			if (e > 0) {
//				// v == β_i 且 e>b  → 对 b=0..min(e-1,7) 全部 +1
//				if (beta_idx[v] != -1) {
//					const int i = beta_idx[v];
//					const int up = std::min(e - 1, 7);
//					for (int b = 0; b <= up; ++b) cnt_beta[i][b]++;
//				}
//				// v == β_i-1 且 e>b → 同理
//				if (bm1_idx[v] != -1) {
//					const int i = bm1_idx[v];
//					const int up = std::min(e - 1, 7);
//					for (int b = 0; b <= up; ++b) cnt_bm1[i][b]++;
//				}
//			}
//		}
//	}
//
//	// 合并得到每个 b 的“最坏冲突”：max_i( cnt_beta[i][b] + cnt_bm1[i][b] )
//	std::array<std::size_t, 8> max_conf; max_conf.fill(0);
//	for (int b = 0; b < 8; ++b) {
//		std::size_t worst = 0;
//		for (int i = 0; i < K; ++i) {
//			worst = std::max(worst, cnt_beta[i][b] + cnt_bm1[i][b]);
//		}
//		max_conf[b] = worst;
//	}
//	return max_conf;
//}

