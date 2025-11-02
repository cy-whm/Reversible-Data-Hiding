#include"BoOu_scheme.h"

#include <nayuki-aric/ArithmeticCoder.hpp>
#include <nayuki-aric/FrequencyTable.hpp>
#include <nayuki-aric/BitIoStream.hpp>

#include<zlib.h>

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



cv::Mat& RDH_ou::get_img()
{
	return _img;
}

void RDH_ou::generate_random_bits()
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

int RDH_ou::get_next_bit()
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

void RDH_ou::extract_half_capacity(std::queue<int>& embedding_capacity, int layer)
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
			embedding_capacity.push(bit);
		}

		return;
	}

	int bit = 0;
	while ((bit = get_next_bit()) != -1)
	{
		embedding_capacity.push(bit);
	}
	
}

int RDH_ou::get_LSB(int row, int col)
{
	uchar pixel_value = _img.at<uchar>(row, col);
	int LSB = static_cast<int>(pixel_value & 0x01);

	return LSB;
}

int RDH_ou::calculate_noise_level(int row, int col)
{
	int w2 = _img.at<uchar>(row, col - 1);
	int w3 = _img.at<uchar>(row + 1, col);
	int w4 = _img.at<uchar>(row, col + 1);
	int w5 = _img.at<uchar>(row + 1, col - 1);
	int w6 = _img.at<uchar>(row + 1, col + 1);
	int w7 = _img.at<uchar>(row + 2, col);
	int w8 = _img.at<uchar>(row, col + 2);
	int w9 = _img.at<uchar>(row + 2, col - 1);
	int w10 = _img.at<uchar>(row - 1, col + 2);
	int w11 = _img.at<uchar>(row + 2, col + 1);
	int w12 = _img.at<uchar>(row + 1, col + 2);
	int w13 = _img.at<uchar>(row + 2, col + 2);
	
	int n = 0;
	n = abs(w2 - w5) + abs(w5 - w9) + abs(w3 - w7) + abs(w4 - w6) + abs(w6 - w11) + abs(w10 - w8) + abs(w8 - w12) + abs(w12 - w13)
		+ abs(w2 - w4) + abs(w5 - w3) + abs(w3 - w6) + abs(w6 - w12) + abs(w9 - w7) + abs(w7 - w11) + abs(w11 - w13);

	return n;
}

std::vector<int> RDH_ou::divide_threshold_intervals(int layer)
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

int RDH_ou::calculate_prediction_error(int row, int col)
{
	int w1 = _img.at<uchar>(row - 1, col);
	int w2 = _img.at<uchar>(row, col - 1);
	int w3 = _img.at<uchar>(row + 1, col);
	int w4 = _img.at<uchar>(row, col + 1);

	return static_cast<int>(_img.at<uchar>(row, col)) - 
		static_cast<int>(std::floor(static_cast<double>(w1 + w2 + w3 + w4) / 4.0));
}

void RDH_ou::derive_multiple_histograms(int layer, const std::vector<int>& intervals)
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

std::vector<int> RDH_ou::derive_location_map(int d_max, int layer, int& count)
{
	int row = _img.rows;
	int col = _img.cols;
	int real_rows = row - 2;
	int real_cols = col - 2;

	std::vector<int> location_map;

	for (int y = 1; y < real_rows; ++y)
	{
		for (int x = 1; x < real_cols; ++x)
		{
			if ((y + x) % 2 != layer)
				continue;

			uchar tmp = _img.at<uchar>(y, x);
		/*	if (tmp > 255 - d_max || tmp < d_max)
			{
				if (tmp < d_max)
					_img.at<uchar>(y, x) = tmp + d_max;
				else
					_img.at<uchar>(y, x) = tmp - d_max;

				location_map.push_back(1);
				count++;
				continue;
			}*/
			uchar& v = _img.at<uchar>(y, x);
			if (v == 255) { v = 254; location_map.push_back(1); count++; }
			else if (v == 0) { v = 1; location_map.push_back(1); count++; }
			else { location_map.push_back(0); }
			//location_map.push_back(0);
		}
	}

	return location_map;
}


void RDH_ou::reset_histograms()
{
	_h = std::vector<std::unordered_map<int, int>>(_histograms);
}

void RDH_ou::reset_aux()
{
	_aux = std::vector<int>();
}


int RDH_ou::get_bin_frequency(int index, int value)
{
	if (index > _h.size() - 1)
	{
		// std::cout << "Exceeding the number of histograms! " << std::endl;
		return 0;
	}

	auto it = _h[index].find(value);
	if (it == _h[index].end())
	{
		// std::cout << "The bin is not exist! " << std::endl;
		return 0;
	}

	return it->second;
}

int RDH_ou::calculate_max_capacity(const std::vector<int>& d)
{
	int sum = 0;
	
	for (int i = 0; i < d.size(); ++i)
	{
		for (int bin = -d[i]; bin < d[i]; ++bin)
		{
			sum += get_bin_frequency(i, bin);
		}
	}

	return sum;
}

int RDH_ou::calculate_capacity(const std::vector<int>& d, const std::vector<int>& b, int upper_bound)
{
	int sum = 0;

	for (int i = 0; i < d.size(); ++i)
	{
		// 首先判断b[i]是否等于d[i]+upper_bound
		if (b[i] == d[i] + upper_bound)
			continue;

		for (int bin = -d[i] + 1; bin < d[i] - 1; ++bin)
		{
			sum += get_bin_frequency(i, bin);
		}
		// 边缘的一对bin
		sum += get_bin_frequency(i, -b[i] - 1) + get_bin_frequency(i, b[i]);
	}

	return sum;
}

double RDH_ou::calculate_distortion(const std::vector<int>& d, const std::vector<int>& b, int upper_bound)
{
	double distortion = 0.0;

	int i = 0;  // 直方图索引
	for (const auto& h_i : _h)
	{
		// 如果当前直方图的边缘扩展仓等于d[i]+upper_bound
		if (b[i] == d[i] + upper_bound)
			continue;

		for (const auto& it : h_i)
		{
			if (it.first == b[i] || it.first == -b[i] - 1)
			{
				distortion += (d[i] * d[i] - d[i] + 0.5) * it.second;
				continue;
			}
			if (it.first < -b[i] - 1 || it.first>b[i])
			{
				distortion += (d[i] * d[i]) * it.second;
				continue;
			}

			if (d[i] > 1)
			{
				if (it.first > -d[i] && it.first < d[i] - 1)
				{
					distortion += (it.first * it.first + it.first + 0.5) * it.second;
					continue;
				}
				if (it.first > -b[i] - 1 && it.first < -d[i] + 1 || it.first >= d[i] - 1 && it.first < b[i])
				{
					distortion += (d[i] * d[i] - 2 * d[i] + 1.5) * it.second;
					continue;
				}
			}	
		}
		++i;
	}

	return distortion;
}

std::vector<unsigned char> RDH_ou::serialization(const std::vector<int>& location_map)
{
	/* intervals​（15个元素，值范围0 - 3315）：
	3315 < 4096（2 ^ 12），因此每个值需要 ​12位 。总位：15 × 12 = 180位。
	 d_opt​（16个元素，值范围1 - 6）：
	 6 < 8（2 ^ 3），每个值需要 ​3位。总位：16 × 3 = 48位。
	 b_offset​（16个元素，值范围0 - 6）：
	 同样需要 ​3位 每值。总位：16 × 3 = 48位。
	 location_map​（131072个元素，值0或1）：
	 每个值需要 ​1位 。总位：131072 × 1 = 131072位。*/

	std::vector<unsigned char> sequence;
	int bit_offset = 0;

	sequence.push_back(0);

	auto write_bits = [&](int value, int bit_width)
		{
			if (value < 0 || value >= (1 << bit_width))
			{
				throw std::out_of_range("值超出位宽表示范围! ");
			}
			for (int i = 0; i < bit_width; i++)
			{
				int byte_index = bit_offset / 8;
				if (byte_index >= sequence.size())
				{
					sequence.push_back(0);
				}
				int bit_index_in_byte = bit_offset % 8;

				int bit_value = (value >> i) & 1;
				// 将位写入字节的相应位置
				if (bit_value)
				{
					sequence[byte_index] |= 0x01 << bit_index_in_byte;
				}
				bit_offset++;
			}
		};

	for (auto x : location_map)
	{
		write_bits(x, 1);
	}

	return sequence;
}

std::vector<unsigned char> RDH_ou::compression(const std::vector<unsigned char>& input, size_t valid_bits)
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

std::vector<unsigned char> RDH_ou::compression(const std::vector<unsigned char>& input)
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

double RDH_ou::compression_ratio(const std::vector<unsigned char>& sequence, const std::vector<unsigned char>& compressed_seq)
{
	return sequence.size() > 0 ? (1.0 - static_cast<double>(compressed_seq.size()) / sequence.size()) * 100.0 : 0.0;
}


int RDH_ou::embed_data(int row, int col, int m, const std::vector<int>& intervals, const std::vector<int>& d_opt, const std::vector<int>& b_offset, int upper_bound)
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

	// 当前b_offset[index]处于∞,即b_opt[index] == d_opt[index] + upper_bound,偏移量(相对于d_opt[index] - 1的偏移)b_offset[index] == upper_bound + 1
	if (b_offset[index] == upper_bound + 1)
	{
		return 1;
	}

	int prediction_error = calculate_prediction_error(row, col);
	uchar tmp = _img.at<uchar>(row, col);
	// 当前处于最外两侧
	if (prediction_error < -d_opt[index] - b_offset[index] || prediction_error > (d_opt[index] - 1) + b_offset[index])
	{
		if (prediction_error < 0)
		{
			_img.at<uchar>(row, col) = tmp - d_opt[index];
			return 1;
		}
		_img.at<uchar>(row, col) = tmp + d_opt[index];
		return 1;
	}
	// 当前处于边缘扩展仓
	if (prediction_error == -d_opt[index] - b_offset[index] || prediction_error == (d_opt[index] - 1) + b_offset[index])
	{
		if (prediction_error < 0)
		{
			_img.at<uchar>(row, col) = tmp - (d_opt[index] - 1) - m;
			return 0;
		}
		_img.at<uchar>(row, col) = tmp + (d_opt[index] - 1) + m;
		return 0;
	}
	// 当前处于固定仓与边缘仓之间
	if (prediction_error > -d_opt[index] - b_offset[index] && prediction_error <-d_opt[index] + 1 || prediction_error > d_opt[index] - 2 && prediction_error < (d_opt[index] - 1) + b_offset[index])
	{
		// 当前d_opt[index] == 1, 这些仓不动
		if (d_opt[index] == 1)
			return 1;


		if (prediction_error < 0)
		{
			_img.at<uchar>(row, col) = tmp - (d_opt[index] - 1);
			return 1;
		}
		_img.at<uchar>(row, col) = tmp  + (d_opt[index] - 1);
		return 1;
	}
	// 当前处于固定仓
	if (prediction_error >= -d_opt[index] + 1 && prediction_error <= d_opt[index] - 2)
	{
		if (prediction_error < 0)
		{
			_img.at<uchar>(row, col) = tmp + prediction_error + 1 - m;
			return 0;
		}
		_img.at<uchar>(row, col) = tmp + prediction_error + m;
		return 0;
	}
	// 其他的不动


	return -1;
}

//template<typename T>
//void RDH_ou::EXTRACT_LSB(T data, int num_bits)
//{
//	
//}

void RDH_ou::substitute_LSB(const std::vector<cv::Point>& location_of_substitute)
{
	if (location_of_substitute.size() != _aux.size())
	{
		std::cout << "辅助信息比特个数与待替换像素点个数不一致! " << std::endl;
		std::cout << "实际替换的像素个数：" << location_of_substitute.size() << "  " << "辅助信息位数：" << _aux.size() << std::endl;
		return;
	}

	for (int j = 0; j < location_of_substitute.size(); j++)
	{
		if (_aux[j] != 0 && _aux[j] != 1) {
			std::cout << "警告: _aux[" << j << "] 包含非二进制值: " << _aux[j] << std::endl;
		}

		cv::Point pt = location_of_substitute[j];
		uchar old_value = _img.at<uchar>(pt.y, pt.x);
		uchar new_value = (old_value & 0xFE) | _aux[j];
		_img.at<uchar>(pt.y, pt.x) = new_value;
	}
}