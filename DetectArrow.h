#pragma once
#define NOMINMAX  // 🔥 This must be BEFORE including Windows.h
#include "Windows.h"
#include "stdafx.h"
#include <opencv2/opencv.hpp>
#include "../onnxruntime/include/onnxruntime_cxx_api.h"
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>

#define INPUT_WIDRH (640)
#define INPUT_HEIGHT (640)
#undef min
#define min(a, b) (((a)<(b))? (a) : (b))
struct Detection {
    int class_id;
    std::string class_name;
    float x, y, width, height;
    float confidence;
    cv::Rect box;
};

const std::vector<std::string> vecName = { "down", "left", "right","up" };
const std::vector<int64_t> input_shape = { 1, 3, INPUT_WIDRH, INPUT_HEIGHT };

cv::Mat loadImage(const std::string& imagePath);
cv::Mat preprocessImage(const cv::Mat& img, int target_width, int target_height,
    cv::Scalar color = cv::Scalar(114, 114, 114));
void BlobFromImage(const cv::Mat& iImg, std::vector<float>& iBlob);
std::unique_ptr<Ort::Session> loadModel(const wchar_t* model_path, Ort::Env& env);
void processResults(Ort::Value& output_tensor, cv::Mat& img, float conf_threshold);
