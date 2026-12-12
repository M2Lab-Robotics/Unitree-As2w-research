#pragma once
#include "policy.hpp"
#include <set>
#include <cmath>

namespace as2w {
struct Mapping {
    std::vector<int> indices;
    Vec16 signs, offsets;
    int mode_machine, mode_pr;
    double state_timeout, inference_budget;
    std::string topic;
    explicit Mapping(const Json& hw) {
        require(hw.at("imu_frame")=="base_link", "Supply the checked base_link IMU convention");
        require(hw.at("motor_indices").is_array() && hw.at("motor_indices").size()==16, "Need 16 SDK indices");
        for (auto v:hw.at("motor_indices")) {
            require(v.is_number_integer(), "SDK indices must be integers");
            const int i=v.get<int>();
            require(i>=0 && i<35, "SDK index out of range"); indices.push_back(i);
        }
        require(std::set<int>(indices.begin(),indices.end()).size()==16, "Duplicated SDK index");
        signs=vector16(hw,"motor_signs"); offsets=vector16(hw,"position_offsets");
        for (double s:signs) require(s==1 || s==-1, "Motor signs must be +/-1");
        for (auto key: {"mode_machine","mode_pr"})
            require(hw.at(key).is_number_integer() && hw.at(key).get<int>()>=0 && hw.at(key).get<int>()<=255, "Invalid state mode");
        mode_machine=hw.at("mode_machine"); mode_pr=hw.at("mode_pr");
        state_timeout=hw.at("state_timeout"); inference_budget=hw.at("max_inference_seconds");
        require(std::isfinite(state_timeout) && state_timeout>0 && std::isfinite(inference_budget) && inference_budget>0, "Invalid timing limits");
        topic=hw.at("state_topic").get<std::string>();
        require(!topic.empty(), "Missing state topic");
    }
};

template<class State>
void validate_motor_modes(const State& state,const Mapping& mapping,const std::vector<int>& expected) {
    for(size_t j=0;j<16;++j)
        require(state.motor_state()[mapping.indices[j]].mode()==expected[j],
                "Unexpected motor mode at policy joint "+std::to_string(j));
}

struct MotorFeedbackWatch {
    Vec16 previous_q{},previous_dq{};
    bool initialized=false;
    double changed_at=0;
    template<class Positions,class Velocities>
    bool update(const Positions& q,const Velocities& dq,double now,double timeout) {
        bool changed=!initialized,moving=false;
        for(size_t j=0;j<16;++j) {
            changed=changed || q[j]!=previous_q[j] || dq[j]!=previous_dq[j];
            moving=moving || std::abs(dq[j])>0.1;
            previous_q[j]=q[j]; previous_dq[j]=dq[j];
        }
        if(changed) changed_at=now;
        initialized=true;
        // Exact whole-vector repetition with nonzero velocity is inconsistent feedback.
        // Quiescent zero-velocity samples may legitimately remain identical.
        return !moving || now-changed_at<=timeout;
    }
};

inline void validate_execution(const Json& hw,const Json& policy) {
    require(hw.contains("verified") && hw.at("verified")==true,"AS2W hardware parameters have not been verified");
    auto limits=vector16(hw,"torque_limits");
    auto model_limits=vector16(policy,"torque_limits");
    auto damping=vector16(hw,"damping_kd");
    auto kp=vector16(policy,"rl_kp"),kd=vector16(policy,"rl_kd");
    for (size_t i=0;i<16;++i) {
        require(limits[i]>0 && limits[i]<=model_limits[i],"Hardware torque limit exceeds model contract or is invalid");
        require(damping[i]>=0,"Invalid stop damping");
        require(kp[i]>=0 && kd[i]>=0,"Invalid model PD gains");
    }
    const auto& modes=hw.at("motor_modes");
    require(modes.is_array() && modes.size()==16,"Need 16 verified motor modes");
    for (const auto& mode:modes)
        require(mode.is_number_integer() && mode.get<int>()>=0 && mode.get<int>()<=255,"Invalid motor mode");
    const double settle=hw.at("settle_seconds");
    require(std::isfinite(settle) && settle>0,"Invalid posture interpolation duration");
    require(hw.at("command_topic").is_string() && !hw.at("command_topic").get<std::string>().empty(),"Missing command topic");
}
}
