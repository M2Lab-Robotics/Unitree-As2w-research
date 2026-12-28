#pragma once
#include "inference_runtime.hpp"
#include <array>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>

namespace as2w {
using Json = nlohmann::json;
using Vec16 = std::array<double,16>;
using Vec3 = std::array<double,3>;
using Quat = std::array<double,4>;
Json yaml_json(const YAML::Node& node);
std::string canonical_json(const Json& value);
std::string sha256(const std::string& value);
std::string read_file(const std::filesystem::path& path);
Vec16 vector16(const Json& config, const std::string& key);
void require(bool condition, const std::string& message);
struct Output {
    std::vector<float> observation, raw_action;
    Vec16 q_des{}, dq_des{};
};
class Policy {
public:
    explicit Policy(const std::filesystem::path& model_or_dir, const std::filesystem::path& config = {});
    Output step(const Vec16& q, const Vec16& dq, const Quat& quaternion, const Vec3& gyro, const Vec3& command = Vec3{});
    void reset();
    size_t history_frames() const { return history_frames_; }
    size_t input_size() const { return model_->input_size(); }
    double control_dt() const { return cfg_.at("control_dt").get<double>(); }
    const std::string& model_hash() const { return model_hash_; }
    const std::string& config_hash() const { return config_hash_; }
    const Vec16& default_pos() const { return default_pos_; }
    const Json& config() const { return cfg_; }
private:
    Json cfg_;
    std::unique_ptr<InferenceRuntime::ONNXModel> model_;
    size_t history_frames_ = 1;
    std::vector<float> history_;
    bool history_initialized_ = false;
    Vec16 default_pos_, scale_, lower_, upper_, alpha_, filtered_{};
    std::array<float,16> previous_{};
    std::string model_hash_, config_hash_;
};
}
