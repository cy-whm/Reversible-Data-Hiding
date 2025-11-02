#pragma once

#include<iostream>
#include<opencv2\opencv.hpp>
#include<zlib.h>
#include<random>
#include <algorithm>
// #include <numeric>   // for std::accumulate
#include<filesystem>
#include<fstream>

namespace fs = std::filesystem;


class RDH_wang
{
public:
	RDH_wang(const cv::Mat& original_img, int payload = 10000)
		:_payload(payload)
		,_orig(original_img.clone())
		,_img(_orig.clone())
	{

	}

	void reset_work() { _orig.copyTo(_img); }
	void reset_bits() { _bits = _bits_master; }
	void reset_load_of_layer(std::queue<int>& embed_capacity) { embed_capacity = _load_of_layer_orig; }

	void allocate_payload(const std::array<double, 3>& p);

	void generate_random_bits();
	std::vector<int> derive_location_map(int channel, int layer, int& count);

	template<typename T>
	std::vector<unsigned char> PACK_BIT(const std::vector<T>& data, int bit_width)
	{
		std::vector<unsigned char> sequence;
		int bit_offset = 0;

		using unsigned_T = typename std::make_unsigned<T>::type;

		sequence.push_back(0);
		auto write_bits = [&](unsigned_T value, int bit_width)
			{
				if (value < 0 || value >= (1 << bit_width))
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
	std::vector<unsigned char> compression(const std::vector<unsigned char>&input);
	double compression_ratio(const std::vector<unsigned char>&sequence, const std::vector<unsigned char>&compressed_seq);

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

	int calculate_prediction_error(int ch, int row, int col, const std::vector<int>& coes);
	void derive_histogram(int ch, int layer, const std::vector<int>& coes);

	std::size_t get_bin_frequency(int value) const;
	std::size_t embedding_capacity(int a, int b) const;
	std::size_t get_last_embedded_idx(int a, int b) const;
	std::size_t get_last_idx_in_layer(int layer) const;
	double embedding_distortion(int a, int b, std::size_t N) const;

	int get_next_bit(int ch);
	void extract_half_capacity(std::queue<int>& out, int ch, int layer);

	int embed_data(int row, int col, int m, int ch, int a_opt, int b_opt, const std::vector<int>& coes, int interval, int layer);

	template<typename T>
	int EXTRACT_LSB(T data)
	{
		using unsigned_T = typename std::make_unsigned<T>::type;
		unsigned_T unsigned_data = static_cast<unsigned_T>(data);

		int bit = static_cast<int>(unsigned_data & 0x01);

		return bit;
	}

	int get_LSB(int ch, int row, int col);
	void substitute_LSB(int ch, const std::vector<cv::Point>& locs);

	void reset_histogram();
	void reset_aux();

	cv::Mat& get_img();

	std::vector<uint8_t> derive_brightness_t_map(int ch, int layer, int brightness_t, int b_opt, const std::vector<int>& coes);
	//int get_pixel_count(int val, int ch, int layer, int b_opt, const std::vector<int>& coes);

	std::size_t estimate_the_conflict(int ch, int layer, int b, const std::vector<int>& intervals, const std::vector<int>& coes);
	//std::array<std::size_t, 8>precompute_max_conflict_per_b_strict(int ch, int layer, const std::vector<int>& intervals, const std::vector<int>& coes);


private:
	int _payload;
	std::vector<int> _aux;
	std::queue<int> _bits_master;
	std::queue<int> _bits;
	std::array<std::queue<int>, 3> _load;
	std::queue<int> _load_of_layer_orig;
	cv::Mat _orig;
	cv::Mat _img;
	struct bin
	{
		std::size_t freq = 0; // 频率
		std::size_t last_idx = 0; // 线性索引：row*cols + col
	};
	std::unordered_map<int, bin> _hist;
};