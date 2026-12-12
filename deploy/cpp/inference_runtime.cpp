/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * Adapted from rl_sar 376d42c: ONNXModel loading and forward inference.
 */
#include "inference_runtime.hpp"
#include <stdexcept>

namespace InferenceRuntime {
ONNXModel::ONNXModel(const std::string& path) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, path.c_str(), options);
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1)
        throw std::runtime_error("Expected one ONNX input and output");
    auto in_type = session_->GetInputTypeInfo(0);
    auto out_type = session_->GetOutputTypeInfo(0);
    auto in = in_type.GetTensorTypeAndShapeInfo();
    auto out = out_type.GetTensorTypeAndShapeInfo();
    input_shape_ = in.GetShape();
    if (input_shape_ != std::vector<int64_t>{1,57} || out.GetShape() != std::vector<int64_t>{1,16} ||
        in.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || out.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Expected float ONNX [1,57] -> [1,16]");
    input_name_ = session_->GetInputNameAllocated(0, Ort::AllocatorWithDefaultOptions()).get();
    output_name_ = session_->GetOutputNameAllocated(0, Ort::AllocatorWithDefaultOptions()).get();
}

std::vector<float> ONNXModel::forward(const std::vector<float>& input) {
    if (input.size() != 57) throw std::runtime_error("Expected 57 observations");
    auto tensor = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float*>(input.data()),
                                                input.size(), input_shape_.data(), input_shape_.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    const auto* data = outputs[0].GetTensorData<float>();
    return {data, data + 16};
}
}
