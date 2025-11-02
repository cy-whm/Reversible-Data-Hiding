#pragma once

#include<iostream>
#include<opencv2/opencv.hpp>
#include<fstream>
#include<random>



class RDH_ou
{
public:
	RDH_ou(const cv::Mat& img, int payload = 10000, int histograms = 16)
		:_payload(payload)
		,_histograms(histograms)
		,_img(img.clone())
		,_h(_histograms)
	{

	}
	cv::Mat& get_img();

	void generate_random_bits();
	int get_next_bit();
	void extract_half_capacity(std::queue<int>& embedding_capacity, int layer);
	int get_LSB(int row, int col);
	
	int calculate_noise_level(int row, int col);
	std::vector<int> divide_threshold_intervals(int layer);
	int calculate_prediction_error(int row, int col);
	void derive_multiple_histograms(int layer, const std::vector<int>& intervals);
	std::vector<int> derive_location_map(int d_max, int layer, int& count);
	void reset_histograms();

	int get_bin_frequency(int index, int value);
	int calculate_max_capacity(const std::vector<int>& d);

	int calculate_capacity(const std::vector<int>& d, const std::vector<int>& b, int upper_bound);
	double calculate_distortion(const std::vector<int>& d, const std::vector<int>& b, int upper_bound);

	std::vector<unsigned char> serialization(const std::vector<int>& location_map);
	std::vector<unsigned char> compression(const std::vector<unsigned char>& input, size_t valid_bits);
	std::vector<unsigned char> compression(const std::vector<unsigned char>& input);
	double compression_ratio(const std::vector<unsigned char>& sequence, const std::vector<unsigned char>& compressed_seq);

	int embed_data(int row, int col, int m, const std::vector<int>& intervals, const std::vector<int>& d_opt, const std::vector<int>& b_offset, int upper_bound);
	// 模版函数必须在类的内部定义，即定义在头文件中
	template<typename T>
	void EXTRACT_LSB(T data, int num_bits)
	{
		// 将数据的低num_bits位提取到_aux中，从最低位(LSB)开始存储
		// 例如：data=0b1101 (13), num_bits=4 → _aux=[1,0,1,1] (LSB first)

		using unsigned_T = typename std::make_unsigned<T>::type;
		unsigned_T unsigned_data = static_cast<unsigned_T>(data);

		if (num_bits < 0 || num_bits > static_cast<int>(sizeof(T) * 8))
		{
			// 位宽不在合法范围
			return;
		}

		for (int i = 0; i < num_bits; i++)
		{
			int bit = (unsigned_data >> i) & 0x01;
			_aux.push_back(bit);
		}
	}
	void substitute_LSB(const std::vector<cv::Point>& location_of_substitute);
	void reset_aux();

private:
	int _payload = 10000;
	int _histograms;
	std::queue<int> _bits;
	std::vector<int> _aux;
	cv::Mat _img;
	std::vector<std::unordered_map<int, int>> _h;
};