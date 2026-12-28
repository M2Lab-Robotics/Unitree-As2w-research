/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * Adapted from rl_sar 376d42c: ONNXModel loading and forward inference.
 */
#include "inference_runtime.hpp"
#include <stdexcept>

namespace InferenceRuntime {
ONNXModel::ONNXModel(const std::string& path, size_t expected_inputs) : expected_inputs_(expected_inputs) {
    if (expected_inputs != 57 && expected_inputs != 342)
        throw std::runtime_error("Unsupported AS2W policy input size");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, path.c_str(), options);
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1)
        throw std::runtime_error("Expected one ONNX input and output");
    auto in_type = session_->GetInputTypeInfo(0);
    auto out_type = session_->GetOutputTypeInfo(0);
    if (in_type.GetONNXType() != ONNX_TYPE_TENSOR || out_type.GetONNXType() != ONNX_TYPE_TENSOR)
        throw std::runtime_error("Expected ONNX tensor input and output");
    auto in = in_type.GetTensorTypeAndShapeInfo();
    auto out = out_type.GetTensorTypeAndShapeInfo();
    input_shape_ = in.GetShape();
    if (input_shape_ != std::vector<int64_t>{1, static_cast<int64_t>(expected_inputs_)} ||
        out.GetShape() != std::vector<int64_t>{1,16} ||
        in.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || out.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected float32 ONNX [1," + std::to_string(expected_inputs_) + "] -> [1,16]");
    input_name_ = session_->GetInputNameAllocated(0, Ort::AllocatorWithDefaultOptions()).get();
    output_name_ = session_->GetOutputNameAllocated(0, Ort::AllocatorWithDefaultOptions()).get();
}

std::vector<float> ONNXModel::forward(const std::vector<float>& input) {
    if (input.size() != expected_inputs_) throw std::runtime_error("Unexpected number of ONNX observations");
    auto tensor = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float*>(input.data()),
                                                input.size(), input_shape_.data(), input_shape_.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    const auto* data = outputs[0].GetTensorData<float>();
    return {data, data + 16};
}
}
