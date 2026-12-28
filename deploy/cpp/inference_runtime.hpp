/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * Adapted from rl_sar 376d42c: library/core/inference_runtime.
 * AS2W accepts one observation or a six-frame history, with 16 actions.
 */
#pragma once
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <string>
#include <vector>

namespace InferenceRuntime {
class ONNXModel {
public:
    ONNXModel(const std::string& path, size_t expected_inputs);
    size_t input_size() const { return expected_inputs_; }
    std::vector<float> forward(const std::vector<float>& input);
private:
    const size_t expected_inputs_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "AS2W"};
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::string input_name_, output_name_;
    std::vector<int64_t> input_shape_;
};
}
