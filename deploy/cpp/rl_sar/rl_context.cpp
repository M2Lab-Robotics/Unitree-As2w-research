/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * AS2W adaptation of StateController, Interpolate and RLControl from rl_sdk.cpp.
 */
#include "rl_context.hpp"
#include "fsm_as2w.hpp"
using namespace as2w;

RL::RL(Policy& policy, const Json& hardware) : policy_(policy) {
    params.config_node=YAML::Load(policy.config().dump());
    params.config_node["fixed_kp"]=params.config_node["rl_kp"];
    params.config_node["fixed_kd"]=params.config_node["rl_kd"];
    params.config_node["max_inference_seconds"]=hardware.at("max_inference_seconds").get<double>();
    params.config_node["settle_seconds"]=hardware.at("settle_seconds").get<double>();
    params.config_node["damping_kd"]=hardware.at("damping_kd").get<std::vector<float>>();
    robot_state.motor_state.resize(16);
    robot_command.motor_command.resize(16);
    auto created=FSMManager::GetInstance().CreateFSM("as2w",this);
    require(bool(created),"AS2W FSM registration failed");
    fsm=*created;
}
void RL::InitRL() {
    policy_.reset();
    output=Output{};
    output.q_des=policy_.default_pos();
    next_policy_={};
    last_policy_={};
    rl_init_done=false;
}
void RL::StateController(const RobotState<float>* state,RobotCommand<float>* command) {
    for (auto& pair:fsm.states_) {
        if (auto s=std::dynamic_pointer_cast<RLFSMState>(pair.second)) {
            s->fsm_state=state; s->fsm_command=command;
        }
    }
    fsm.Run();
}
void RL::RunModel() {
    auto now=std::chrono::steady_clock::now();
    if (now<next_policy_) return;
    if (last_policy_!=std::chrono::steady_clock::time_point{})
        max_policy_interval_ms=std::max(max_policy_interval_ms,std::chrono::duration<double>(now-last_policy_).count()*1000);
    last_policy_=now;
    Vec16 q{},dq{};
    Quat quat{};
    Vec3 gyro{};
    std::copy_n(robot_state.motor_state.q.begin(),16,q.begin());
    std::copy_n(robot_state.motor_state.dq.begin(),16,dq.begin());
    std::copy_n(robot_state.imu.quaternion.begin(),4,quat.begin());
    std::copy_n(robot_state.imu.gyroscope.begin(),3,gyro.begin());
    output=policy_.step(q,dq,quat,gyro,{control.x,control.y,control.yaw});
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-now).count();
    ++inferences; ++episode_length_buf;
    max_inference_ms=std::max(max_inference_ms,elapsed*1000);
    require(elapsed<=params.Get<double>("max_inference_seconds"),"Inference time budget exceeded");
    const auto period=std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(policy_.control_dt()));
    if (next_policy_==std::chrono::steady_clock::time_point{}) next_policy_=now;
    next_policy_+=period;
    if (next_policy_<std::chrono::steady_clock::now()) next_policy_=std::chrono::steady_clock::now()+period;
}

bool RLFSMState::Interpolate(
    float& percent,
    const std::vector<float>& start_pos,
    const std::vector<float>& target_pos,
    float duration_seconds,
    const std::string& description,
    bool use_fixed_gains)
{
    if (percent >= 1.0f)
    {
        return false;
    }

    int required_frames = std::max(1, static_cast<int>(std::ceil(duration_seconds / rl.params.Get<float>("dt"))));
    float step = 1.0f / required_frames;

    percent += step;
    percent = std::min(percent, 1.0f);

    auto kp = use_fixed_gains ? rl.params.Get<std::vector<float>>("fixed_kp") : rl.params.Get<std::vector<float>>("rl_kp");
    auto kd = use_fixed_gains ? rl.params.Get<std::vector<float>>("fixed_kd") : rl.params.Get<std::vector<float>>("rl_kd");

    for (int i = 0; i < rl.params.Get<int>("num_of_dofs"); ++i)
    {
        fsm_command->motor_command.q[i] = (1 - percent) * start_pos[i] + percent * target_pos[i];
        fsm_command->motor_command.dq[i] = 0;
        fsm_command->motor_command.kp[i] = kp[i];
        fsm_command->motor_command.kd[i] = kd[i];
        fsm_command->motor_command.tau[i] = 0;
    }

    if (!description.empty())
    {
        LOGGER::PrintProgress(percent, description);
    }

    if (percent >= 1.0f)
    {
        return false;
    }

    return true;
}

void RLFSMState::RLControl() {
    // The upstream producer/consumer output is a bounded latest target here.
    // Inference is decimated within the control loop, avoiding an unbounded queue.
    rl.RunModel();
    const auto kp=rl.params.Get<std::vector<float>>("rl_kp");
    const auto kd=rl.params.Get<std::vector<float>>("rl_kd");
    for (size_t i=0;i<16;++i) {
        fsm_command->motor_command.q[i]=rl.output.q_des[i];
        fsm_command->motor_command.dq[i]=rl.output.dq_des[i];
        fsm_command->motor_command.kp[i]=kp[i]; fsm_command->motor_command.kd[i]=kd[i];
        fsm_command->motor_command.tau[i]=0;
    }
}
