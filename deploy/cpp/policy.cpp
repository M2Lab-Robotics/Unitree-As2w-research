/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */
// AS2W contract adapted from rl_sar Go2W observations and the project's PolicyRuntime.
#include "policy.hpp"
#include <openssl/evp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace as2w {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream), "Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}
std::string sha256(const std::string& value) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int size = 0;
    require(EVP_Digest(value.data(), value.size(), digest, &size, EVP_sha256(), nullptr) == 1, "SHA256 failed");
    std::ostringstream result;
    for (unsigned i=0; i<size; ++i) result << std::hex << std::setw(2) << std::setfill('0') << int(digest[i]);
    return result.str();
}
Json yaml_json(const YAML::Node& node) {
    if (node.IsMap()) {
        Json result=Json::object();
        for (auto item: node) result[item.first.as<std::string>()]=yaml_json(item.second);
        return result;
    }
    if (node.IsSequence()) {
        Json result=Json::array();
        for (auto item: node) result.push_back(yaml_json(item));
        return result;
    }
    if (node.IsNull()) return nullptr;
    const auto value=node.as<std::string>();
    if (node.Tag()=="!" || node.Tag()=="tag:yaml.org,2002:str") return value;
    auto parsed=Json::parse(value, nullptr, false);
    return parsed.is_discarded() ? Json(value) : parsed;
}
// Match Python json.dumps(..., sort_keys=True), including separator spaces.
std::string canonical_json(const Json& value) {
    if (!value.is_object() && !value.is_array()) return value.dump(-1, ' ', true);
    std::string result=value.is_object() ? "{" : "[";
    bool first=true;
    for (auto it=value.begin(); it!=value.end(); ++it) {
        if (!first) result+=", ";
        first=false;
        if (value.is_object()) result+=Json(it.key()).dump(-1, ' ', true)+": ";
        result+=canonical_json(it.value());
    }
    return result+(value.is_object() ? "}" : "]");
}
Vec16 vector16(const Json& config, const std::string& key) {
    auto values=config.at(key).get<std::vector<double>>();
    require(values.size()==16, key+" must have 16 entries");
    Vec16 result;
    for (size_t i=0;i<16;++i) { require(std::isfinite(values[i]), "Non-finite "+key); result[i]=values[i]; }
    return result;
}
Policy::Policy(const std::filesystem::path& model_or_dir, const std::filesystem::path& config_override) {
    const auto model = std::filesystem::is_directory(model_or_dir) ? model_or_dir/"policy.onnx" : model_or_dir;
    require(model.extension()==".onnx" && std::filesystem::is_regular_file(model), "Expected an ONNX file or policy directory");
    const auto config = config_override.empty() ? model.parent_path()/"policy.yaml" : config_override;
    cfg_=yaml_json(YAML::LoadFile(config.string()));
    auto metadata_path=model; metadata_path.replace_extension(".json");
    const auto metadata=Json::parse(read_file(metadata_path));
    model_hash_=sha256(read_file(model));
    config_hash_=sha256(canonical_json(cfg_));
    require(metadata.at("policy_sha256")==model_hash_, "Policy checksum mismatch");
    require(metadata.at("config_sha256")==config_hash_, "Policy and configuration differ");
    require(cfg_.at("num_observations")==57 && cfg_.at("num_of_dofs")==16 &&
            cfg_.at("observations_history")==Json::array(), "Expected AS2W 57/16 frame contract");
    // Legacy single-frame exports may contain only the two hashes.
    if (metadata.contains("history_frames")) {
        const auto& frames = metadata.at("history_frames");
        require(frames.is_number_integer() && (frames==1 || frames==6), "Invalid policy history_frames");
        history_frames_ = frames.get<size_t>();
    }
    const size_t expected_inputs = 57 * history_frames_;
    if (metadata.contains("history_frames") || metadata.contains("inputs")) {
        const auto& inputs = metadata.at("inputs");
        require(inputs.is_number_integer() && inputs==expected_inputs, "Invalid policy inputs");
    }
    if (metadata.contains("outputs"))
        require(metadata.at("outputs").is_number_integer() && metadata.at("outputs")==16, "Invalid policy outputs");
    if (history_frames_==6) {
        require(metadata.at("history_order")=="newest_to_oldest" &&
                metadata.at("history_initialization")=="repeat_first_frame", "Invalid policy history contract");
        history_.resize(expected_inputs);
    } else {
        require(!metadata.contains("history_order") && !metadata.contains("history_initialization"),
                "Unexpected history metadata for single-frame policy");
    }
    require(cfg_.at("observations")==Json({"ang_vel","gravity_vec","commands","dof_pos","dof_vel","actions"}), "Observation order mismatch");
    require(cfg_.at("wheel_indices")==Json({12,13,14,15}), "Wheel order mismatch");
    const std::vector<std::string> legs={"FR","FL","RR","RL"};
    Json joints=Json::array();
    for (const auto& leg: legs) for (const auto& joint: {"hip","thigh","calf"}) joints.push_back(leg+"_"+joint);
    for (const auto& leg: legs) joints.push_back(leg+"_foot");
    require(cfg_.at("joint_names")==joints, "AS2W joint order mismatch");
    const double dt=control_dt(), physical_dt=cfg_.at("dt");
    require(std::isfinite(dt) && dt>0 && std::abs(dt-physical_dt*cfg_.at("decimation").get<int>())<1e-10, "Invalid control period");
    default_pos_=vector16(cfg_,"default_dof_pos"); scale_=vector16(cfg_,"action_scale");
    lower_=vector16(cfg_,"clip_actions_lower"); upper_=vector16(cfg_,"clip_actions_upper");
    auto cutoff=vector16(cfg_,"filter_cutoff_hz");
    for (size_t i=0;i<16;++i) {
        require(lower_[i]<=upper_[i] && cutoff[i]>=0, "Invalid action limits or filter");
        alpha_[i]=1-std::exp(-2*std::acos(-1.0)*cutoff[i]*dt);
    }
    for (auto key: {"clip_obs","ang_vel_scale","dof_pos_scale","dof_vel_scale"})
        require(std::isfinite(cfg_.at(key).get<double>()), "Non-finite observation scale");
    require(cfg_.at("clip_obs").get<double>()>0, "Invalid observation clipping");
    model_=std::make_unique<InferenceRuntime::ONNXModel>(model.string(), expected_inputs);
}
void Policy::reset() {
    previous_.fill(0);
    filtered_.fill(0);
    std::fill(history_.begin(), history_.end(), 0.f);
    history_initialized_ = false;
}
Output Policy::step(const Vec16& q, const Vec16& dq, const Quat& quat, const Vec3& gyro, const Vec3& command) {
    Output output;
    output.observation.reserve(input_size());
    const double limit=cfg_.at("clip_obs");
    auto append=[&](double x, double scale=1.0) {
        require(std::isfinite(x), "Non-finite observation");
        const float value=static_cast<float>(std::clamp(x,-limit,limit)*scale);
        require(std::isfinite(value), "Observation overflow");
        output.observation.push_back(value);
    };
    double norm=0;
    for (auto v: quat) { require(std::isfinite(v), "Invalid IMU quaternion"); norm+=v*v; }
    norm=std::sqrt(norm);
    require(std::isfinite(norm) && norm>=1e-6, "Invalid IMU quaternion");
    const double w=quat[0]/norm,x=quat[1]/norm,y=quat[2]/norm,z=quat[3]/norm;
    for (double v: gyro) append(v,cfg_.at("ang_vel_scale"));
    append(static_cast<float>(2*(w*y-x*z)));
    append(static_cast<float>(-2*(w*x+y*z)));
    append(static_cast<float>(2*(x*x+y*y)-1));
    for (int i=0;i<3;++i) append(command[i],cfg_.at("commands_scale").at(i));
    for (size_t i=0;i<16;++i) {
        require(std::isfinite(q[i]) && std::isfinite(dq[i]), "Non-finite motor state");
        append(i<12 ? static_cast<double>(static_cast<float>(q[i]))-default_pos_[i] : 0, cfg_.at("dof_pos_scale"));
    }
    for (double v: dq) append(v,cfg_.at("dof_vel_scale"));
    for (float v: previous_) append(v);
    if (history_frames_ > 1) {
        const auto& frame = output.observation;
        if (!history_initialized_) {
            for (size_t offset=0; offset<history_.size(); offset+=57)
                std::copy(frame.begin(), frame.end(), history_.begin()+offset);
            history_initialized_ = true;
        } else {
            std::copy_backward(history_.begin(), history_.end()-57, history_.end());
            std::copy(frame.begin(), frame.end(), history_.begin());
        }
        output.observation = history_;
    }
    output.raw_action=model_->forward(output.observation);
    output.q_des=default_pos_;
    for (size_t i=0;i<16;++i) {
        const float raw=output.raw_action[i];
        require(std::isfinite(raw), "Non-finite policy output");
        previous_[i]=raw;
        filtered_[i]=alpha_[i]*raw+(1-alpha_[i])*filtered_[i];
        const double action=std::clamp(filtered_[i],lower_[i],upper_[i])*scale_[i];
        if (i<12) output.q_des[i]+=action; else output.dq_des[i]=action;
        require(std::isfinite(output.q_des[i]) && std::isfinite(output.dq_des[i]), "Non-finite policy target");
    }
    return output;
}
}
