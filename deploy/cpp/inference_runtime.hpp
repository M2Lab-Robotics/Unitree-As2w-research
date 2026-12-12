/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * Adapted from rl_sar 376d42c: library/core/inference_runtime.
 * AS2W keeps only ONNX and validates its fixed, stateless 57/16 interface.
 */
#pragma once
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <string>
#include <vector>

namespace InferenceRuntime {
class ONNXModel {
public:
    explicit ONNXModel(const std::string& path);
    std::vector<float> forward(const std::vector<float>& input);
private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "AS2W"};
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::string input_name_, output_name_;
    std::vector<int64_t> input_shape_;
};
}
