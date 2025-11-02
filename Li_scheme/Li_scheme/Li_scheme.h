#pragma once

#include<iostream>
#include<opencv2/opencv.hpp>
#include<zlib.h>
#include<random>
#include<filesystem>
#include<fstream>

namespace fs = std::filesystem;

class RDH_li
{
public:
	RDH_li(const cv::Mat& img, int payload = 10000, int histograms = 16)
		:_payload(payload)
		,_histograms(histograms)
		,_img(img.clone())
		,_h(_histograms)
	{

	}
	void generate_random_bits();
	cv::Mat& get_img();

	std::vector<int> derive_location_map(int layer);

	template<typename T>
	std::vector<unsigned char> PACK_BIT(const std::vector<T>& data, int bit_width)
	{
		std::vector<unsigned char> sequence;
		int bit_offset = 0;

		using unsigned_T = typename std::make_unsigned<T>::type;

		sequence.push_back(0);
		auto write_bits = [&](unsigned_T value, int bit_width)
			{
				if (value < 0 || value >= (1<<bit_width))
				{
					throw std::out_of_range("值超出位宽表示范围！");
				}
				for (int i = 0; i < bit_width; i++)
				{
					int byte_index = bit_offset / 8;
					if (byte_index >= sequence.size())
					{
						sequence.push_back(0);
					}

					int bit_index_in_byte = bit_offset % 8;

					int bit_value = (value >> i) & 0x01;
					// 将位写入字节的相应位置
					if (bit_value)
					{
						sequence[byte_index] |= 0x01 << bit_index_in_byte;
					}
					bit_offset++;
				}
			};

		for (auto x : data)
		{
			unsigned_T unsigned_data = static_cast<unsigned_T>(x);

			write_bits(x, bit_width);
		}

		return sequence;
	}

	std::vector<unsigned char> compression(const std::vector<unsigned char>& input, size_t valid_bits);
	double compression_ratio(const std::vector<unsigned char>& sequence, const std::vector<unsigned char>& compressed_seq);

	template<typename T>
	void EXTRACT_BIT(T data, int bit_width)
	{
		// 将数据的低num_bits位提取到_aux中，从最低位(LSB)开始存储
		// 例如：data=0b1101 (13), num_bits=4 → _aux=[1,0,1,1] (LSB first)

		using unsigned_T = typename std::make_unsigned<T>::type;
		unsigned_T unsigned_data = static_cast<unsigned_T>(data);

		if (bit_width < 0 || bit_width > static_cast<int>(sizeof(T) * 8))
		{
			// 位宽不在合法范围
			throw std::out_of_range("位宽超出类型表示范围！");
		}

		for (int i = 0; i < bit_width; i++)
		{
			int bit = static_cast<int>((unsigned_data >> i) & 0x01);
			_aux.push_back(bit);
		}
	}

	int calculate_noise_level(int row, int col);
	std::vector<int> divide_threshold_intervals(int layer);
	int calculate_prediction_error(int row, int col);
	void derive_multiple_histograms(int layer, const std::vector<int>& intervals);
	void reset_histograms();

	int get_bin_frequency(int index, int key);
	int calculate_max_capacity();

	int calculate_capacity(const std::vector<int>& b, int upper_bound);
	int calculate_distortion(const std::vector<int>& b, int upper_bound);

	int get_next_bit();
	void extract_half_capacity(std::queue<int>& embed_capacity, int layer);

	int embed_data(int row, int col, int upper_bound, int m, const std::vector<int>& intervals, const std::vector<int>& b_opt);

	template<typename T>
	int EXTRACT_LSB(T data)
	{
		using unsigned_T = typename std::make_unsigned<T>::type;
		unsigned_T unsigned_data = static_cast<unsigned_T>(data);

		int bit = static_cast<int>(unsigned_data & 0x01);

		return bit;
	}

	int get_LSB(int row, int col);
	bool substitute_LSB(const std::vector<cv::Point>& location_of_substitute);
	void reset_aux();


	int count_all_histograms();

private:
	int _payload;
	int _histograms;
	std::vector<int> _aux;
	std::queue<int> _bits;
	cv::Mat _img;
	std::vector<std::unordered_map<int, int>> _h;
};
