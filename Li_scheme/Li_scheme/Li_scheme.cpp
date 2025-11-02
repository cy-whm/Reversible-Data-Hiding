#include"Li_scheme.h"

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

void RDH_li::generate_random_bits()
{
	std::random_device rd;
	std::mt19937 gen(rd());
	std::bernoulli_distribution dist(0.5);

	for (int i = 0; i < _payload; i++)
	{
		int bit = dist(gen) ? 1 : 0;
		_bits.push(bit);
	}
}

cv::Mat& RDH_li::get_img()
{
	return _img;
}

std::vector<int> RDH_li::derive_location_map(int layer)
{
	CV_Assert(_img.type() == CV_8UC1);
	CV_Assert(layer == 0 || layer == 1);

	int row = _img.rows;
	int col = _img.cols;
	int real_row = row - 2;
	int real_col = col - 2;

	std::vector<int> location_map;
	location_map.reserve(((real_row - 2) * (real_col - 2) + 1) / 2);

	for (int y = 1; y < real_row; y++)
	{
		for (int x = 1; x < real_col; x++)
		{
			if ((y + x) % 2 != layer)
				continue;

			uchar& v = _img.at<uchar>(y, x);
			if (v == 255) { v = 254; location_map.push_back(1); }
			else if (v == 0) { v = 1; location_map.push_back(1); }
			else { location_map.push_back(0); }
		}
	}

	return location_map;
}

std::vector<unsigned char> RDH_li::compression(const std::vector<unsigned char>& input, size_t valid_bits)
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

double RDH_li::compression_ratio(const std::vector<unsigned char>&sequence, const std::vector<unsigned char>&compressed_seq)
{
	return sequence.size() > 0 ? (1.0 - static_cast<double>(compressed_seq.size()) / sequence.size()) * 100.0 : 0.0;
}

int RDH_li::calculate_noise_level(int row, int col)
{
	if (_img.empty()) 
	{
		std::cerr << "Error: Image is empty" << std::endl;
		return -1;
	}

	if (_img.type() != CV_8U) 
	{
		std::cerr << "Error: Expected CV_8U image type" << std::endl;
		return -1;
	}

	if (row < 1 || row >= _img.rows - 2 || col < 1 || col >= _img.cols - 2)  
	{
		return -1;
	}

	int w2 = static_cast<int>(_img.at<uchar>(row, col - 1));
	int w3 = static_cast<int>(_img.at<uchar>(row + 1, col));
	int w4 = static_cast<int>(_img.at<uchar>(row, col + 1));
	int w5 = static_cast<int>(_img.at<uchar>(row + 1, col - 1));
	int w6 = static_cast<int>(_img.at<uchar>(row + 1, col + 1));
	int w7 = static_cast<int>(_img.at<uchar>(row + 2, col));
	int w8 = static_cast<int>(_img.at<uchar>(row, col + 2));
	int w9 = static_cast<int>(_img.at<uchar>(row + 2, col - 1));
	int w10 = static_cast<int>(_img.at<uchar>(row - 1, col + 2));
	int w11 = static_cast<int>(_img.at<uchar>(row + 2, col + 1));
	int w12 = static_cast<int>(_img.at<uchar>(row + 1, col + 2));
	int w13 = static_cast<int>(_img.at<uchar>(row + 2, col + 2));

	int n = 0;
	n = (abs(w2 - w5) + abs(w5 - w9) + abs(w3 - w7) + abs(w4 - w6) + abs(w6 - w11) + abs(w10 - w8) + abs(w8 - w12) + abs(w12 - w13)
		+ abs(w2 - w4) + abs(w5 - w3) + abs(w3 - w6) + abs(w6 - w12) + abs(w9 - w7) + abs(w7 - w11) + abs(w11 - w13));

	return n;
}

std::vector<int> RDH_li::divide_threshold_intervals(int layer)
{
	int row = _img.rows;
	int col = _img.cols;
	int real_row = row - 2;
	int real_col = col - 2;

	std::vector<int> noise_level_sequence;

	for (int y = 1; y < real_row; ++y)
	{
		for (int x = 1; x < real_col; ++x)
		{
			if ((y + x) % 2 != layer)
				continue;

			int n = calculate_noise_level(y, x);
			noise_level_sequence.push_back(n);
		}
	}

	std::sort(noise_level_sequence.begin(), noise_level_sequence.end());

	std::vector<int> threshold;
	int intervals = _histograms - 1;
	int count = 1;
	for (int j = 0; j < intervals; ++j)
	{
		while (count < noise_level_sequence.size())
		{
			if (static_cast<double>(count) / static_cast<double>(noise_level_sequence.size()) < static_cast<double>(j + 1) / static_cast<double>(_histograms))
			{
				++count;
				continue;
			}

			threshold.push_back(noise_level_sequence[count]);
			++count;
			break;
		}
	}

	return threshold;
}

int RDH_li::calculate_prediction_error(int row, int col)
{
	if (_img.empty())
	{
		throw std::invalid_argument("Error: Image is empty");
	}
	if (_img.type() != CV_8U)
	{
		throw std::invalid_argument("Error: Expected CV_8U image type" + std::to_string(_img.type()));
	}
	if (row < 1 || row >= _img.rows - 1 || col < 1 || col >= _img.cols - 1)
	{
		throw std::out_of_range("Pixel coordinates (" + std::to_string(row) + ", " + std::to_string(col) + ") out of valid range");
	}

	int w1 = _img.at<uchar>(row - 1, col);
	int w2 = _img.at<uchar>(row, col - 1);
	int w3 = _img.at<uchar>(row + 1, col);
	int w4 = _img.at<uchar>(row, col + 1);

	return static_cast<int>(_img.at<uchar>(row, col)) -
		static_cast<int>(std::floor(static_cast<double>(w1 + w2 + w3 + w4) / 4.0));
}

void RDH_li::derive_multiple_histograms(int layer, const std::vector<int>& intervals)
{
	int row = _img.rows;
	int col = _img.cols;
	int real_row = row - 2;
	int real_col = col - 2;

	for (int y = 1; y < real_row; ++y)
	{
		for (int x = 1; x < real_col; ++x)
		{
			if ((y + x) % 2 != layer)
				continue;

			int noise_level = calculate_noise_level(y, x);
			auto it = std::upper_bound(intervals.begin(), intervals.end(), noise_level);
			int interval_index = std::distance(intervals.begin(), it) - 1;

			int prediction_error = calculate_prediction_error(y, x);

			if (interval_index < 0)
			{
				_h[0][prediction_error]++;
				continue;
			}
			if (noise_level == intervals[interval_index])
			{
				_h[interval_index][prediction_error]++;
				continue;
			}
			_h[interval_index + 1][prediction_error]++;
		}
	}
}

void RDH_li::reset_histograms()
{
	_h = std::vector<std::unordered_map<int, int>>(_histograms);
}

void RDH_li::reset_aux()
{
	_aux = std::vector<int>();
}


int RDH_li::get_bin_frequency(int index, int key)
{
	if (index > _h.size() - 1)
	{
		// std::cout << "Exceeding the number of histograms! " << std::endl;
		throw std::invalid_argument("Exceeding the number of histograms");
	}

	auto it = _h[index].find(key);
	if (it == _h[index].end())
	{
		// std::cout << "The bin is not exist! " << std::endl;
		return 0;
	}

	return it->second;
}

int RDH_li::calculate_max_capacity()
{
	int sum = 0;

	for (int i = 0; i < _h.size(); ++i)
	{
		for (int bin = -1; bin <= 0; ++bin)
		{
			sum += get_bin_frequency(i, bin);
		}
	}

	return sum;
}

int RDH_li::calculate_capacity(const std::vector<int>& b, int upper_bound)
{
	if (_h.empty()) 
	{
		throw std::runtime_error("The histogram data is empty");
	}

	if (b.size() != _h.size())
	{
		throw std::invalid_argument("The number of indexes in the warehouse does not match the number of indexes in the histogram! Expected: " + 
			std::to_string(_h.size()) + ", In fact:: " +
			std::to_string(b.size()));
	}

	if (upper_bound < 0) 
	{
		throw std::invalid_argument("The upper_bound cannot be a negative number");
	}

	int sum = 0;

	for (int i = 0; i < b.size(); ++i)
	{
		// 首先判断b[i]是否等于upper_bound
		if (b[i] == upper_bound)
			continue;

		// 边缘的一对bin
		sum += get_bin_frequency(i, -b[i] - 1) + get_bin_frequency(i, b[i]);
	}

	return sum;
}

int RDH_li::calculate_distortion(const std::vector<int>& b, int upper_bound)
{
	if (_h.empty())
	{
		throw std::runtime_error("The histogram data is empty");
	}

	if (b.size() != _h.size())
	{
		throw std::invalid_argument("The number of indexes in the warehouse does not match the number of indexes in the histogram! Expected: " +
			std::to_string(_h.size()) + ", In fact:: " +
			std::to_string(b.size()));
	}

	if (upper_bound < 0)
	{
		throw std::invalid_argument("The upper_bound cannot be a negative number");
	}

	int distortion = 0;

	int i = 0;  // 直方图的索引
	for (const auto& h_i : _h)
	{
		// 如果当前直方图的扩展仓等于upper_bound
		if (b[i] == upper_bound)
			continue;

		for (const auto& it : h_i)
		{
			if (it.first >= -b[i] - 1 && it.first <= b[i])
				continue;

			distortion += get_bin_frequency(i, it.first);
		}
		++i;
	}

	return distortion;
}

int RDH_li::get_next_bit()
{
	if (_bits.empty())
	{
		// 队列为空
		return -1;
	}

	int front_bit = _bits.front();
	_bits.pop();
	return front_bit;
}

void RDH_li::extract_half_capacity(std::queue<int>& embed_capacity, int layer)
{
	if (layer == 0)
	{
		int size = _bits.size();
		int capacity = size / 2;

		for (int i = 0; i < capacity; i++)
		{
			int bit = get_next_bit();
			if (bit == -1)
			{
				break;
			}
			embed_capacity.push(bit);
		}

		return;
	}

	int bit = 0;
	while ((bit = get_next_bit()) != -1)
	{
		embed_capacity.push(bit);
	}
}

int RDH_li::embed_data(int row, int col, int upper_bound, int m, const std::vector<int>& intervals, const std::vector<int>& b_opt)
{
	int noise_level = calculate_noise_level(row, col);
	auto it = std::upper_bound(intervals.begin(), intervals.end(), noise_level);
	int interval_index = std::distance(intervals.begin(), it) - 1;

	int index = 0;
	if (interval_index < 0)
	{
		index = 0;
	}
	else if (noise_level == intervals[interval_index])
	{
		index = interval_index;
	}
	else
	{
		index = interval_index + 1;
	}

	// 当前b_opt[index]处于∞,即b_opt[index] == upper_bound
	if (b_opt[index] == upper_bound)
	{
		// 不做任何
		return 1;
	}

	int prediction_error = calculate_prediction_error(row, col);
	uchar tmp = _img.at<uchar>(row, col) - prediction_error;
	// 当前处于最外两侧
	if (prediction_error < -b_opt[index] - 1 || prediction_error > b_opt[index])
	{
		if (prediction_error < 0)
		{
			_img.at<uchar>(row, col) = tmp + prediction_error - 1;
			return 1;
		}
		_img.at<uchar>(row, col) = tmp + prediction_error + 1;
		return 1;
	}
	// 当前处于扩展仓位
	if (prediction_error == -b_opt[index] - 1 || prediction_error == b_opt[index])
	{
		if (prediction_error < 0)
		{
			_img.at<uchar>(row, col) = tmp + prediction_error - m;
			return 0;
		}
		_img.at<uchar>(row, col) = tmp + prediction_error + m;
		return 0;
	}
	// 当前处于中间不变的位置
	if (prediction_error > -b_opt[index] - 1 && prediction_error < b_opt[index])
	{
		// 当前访问像素是出于不变仓位，没有嵌入数据
		return 1;
	}

	return -1;
}

int RDH_li::get_LSB(int row, int col)
{
	uchar pixel = _img.at<uchar>(row, col);

	return EXTRACT_LSB(pixel);
}

bool RDH_li::substitute_LSB(const std::vector<cv::Point>& location_of_substitute)
{
	if (location_of_substitute.size() != _aux.size())
	{
		std::cout << "辅助信息比特个数与待替换像素点个数不一致! " << std::endl;
		return false;
	}

	for (int j = 0; j < location_of_substitute.size(); j++)
	{
		if (_aux[j] != 0 && _aux[j] != 1) {
			std::cout << "警告: _aux[" << j << "] 包含非二进制值: " << _aux[j] << std::endl;
			return false;
		}

		cv::Point pt = location_of_substitute[j];
		uchar old_value = _img.at<uchar>(pt.y, pt.x);
		uchar new_value = (old_value & 0xFE) | _aux[j];
		_img.at<uchar>(pt.y, pt.x) = new_value;
	}

	return true;
}

int RDH_li::count_all_histograms()
{
	if (_h.empty())
	{
		std::cout << "多直方图对空！" << std::endl;

		return 0;
	}

	int count = 0;
	for (const auto& h_i : _h)
	{
		for (const auto& x : h_i)
		{
			count += x.second;
		}
	}

	return count;
}