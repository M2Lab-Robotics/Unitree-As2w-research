/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * AS2W subset of rl_sar rl_sdk.hpp: state/command, parameters and FSM context.
 */
#pragma once
#include "fsm.hpp"
#include "../policy.hpp"
#include <chrono>
#include <cmath>
#include <functional>
#include <yaml-cpp/yaml.h>

template <typename T>
struct RobotCommand
{
    struct MotorCommand
    {
        std::vector<int> mode;
        std::vector<T> q;
        std::vector<T> dq;
        std::vector<T> tau;
        std::vector<T> kp;
        std::vector<T> kd;

        void resize(size_t num_joints)
        {
            mode.resize(num_joints, 0);
            q.resize(num_joints, 0.0f);
            dq.resize(num_joints, 0.0f);
            tau.resize(num_joints, 0.0f);
            kp.resize(num_joints, 0.0f);
            kd.resize(num_joints, 0.0f);
        }
    } motor_command;
};

template <typename T>
struct RobotState
{
    struct IMU
    {
        std::vector<T> quaternion = {1.0f, 0.0f, 0.0f, 0.0f}; // w, x, y, z
        std::vector<T> gyroscope = {0.0f, 0.0f, 0.0f};
        std::vector<T> accelerometer = {0.0f, 0.0f, 0.0f};
    } imu;

    struct MotorState
    {
        std::vector<T> q;
        std::vector<T> dq;
        std::vector<T> ddq;
        std::vector<T> tau_est;
        std::vector<T> cur;

        void resize(size_t num_joints)
        {
            q.resize(num_joints, 0.0f);
            dq.resize(num_joints, 0.0f);
            ddq.resize(num_joints, 0.0f);
            tau_est.resize(num_joints, 0.0f);
            cur.resize(num_joints, 0.0f);
        }
    } motor_state;
};

namespace Input {
enum class Keyboard { None, P, Num0, Num1, Num9 };
enum class Gamepad { None, A, B, LB_X, RB_DPadUp };
}
struct Control {
    Input::Keyboard current_keyboard = Input::Keyboard::None;
    Input::Gamepad current_gamepad = Input::Gamepad::None;
    float x=0, y=0, yaw=0;
    void ClearInput() { current_keyboard=Input::Keyboard::None; current_gamepad=Input::Gamepad::None; }
};
struct YamlParams
{
    YAML::Node config_node;

    // Get config value by key
    // WARNING: For vectors/containers, store result in a variable before using iterators/references:
    //   ✓ auto vec = params.Get<std::vector<int>>("key"); vec.begin()
    //   ✗ params.Get<std::vector<int>>("key").begin()  // dangling reference!
    template<typename T>
    T Get(const std::string& key, const T& default_value = T()) const
    {
        if (config_node[key])
        {
            return config_node[key].as<T>();
        }
        return default_value;
    }

    bool Has(const std::string& key) const
    {
        return config_node[key].IsDefined();
    }
};

class RL {
public:
    explicit RL(as2w::Policy& policy, const as2w::Json& hardware);
    YamlParams params;
    FSM fsm;
    Control control;
    RobotState<float> robot_state, now_state, start_state;
    RobotCommand<float> robot_command;
    bool rl_init_done=false;
    bool hold_current=false;
    std::vector<float> hold_q;
    uint64_t episode_length_buf=0;
    size_t inferences=0;
    double max_inference_ms=0;
    double max_policy_interval_ms=0;
    as2w::Output output;
    void InitRL();
    void StateController(const RobotState<float>* state, RobotCommand<float>* command);
    void RunModel();
private:
    as2w::Policy& policy_;
    std::chrono::steady_clock::time_point next_policy_{};
    std::chrono::steady_clock::time_point last_policy_{};
};

class RLFSMState : public FSMState
{
public:
    RLFSMState(RL& rl, const std::string& name)
        : FSMState(name), rl(rl), fsm_state(nullptr), fsm_command(nullptr) {}

    RL& rl;
    const RobotState<float> *fsm_state;
    RobotCommand<float> *fsm_command;

    bool Interpolate(
        float& percent,
        const std::vector<float>& start_pos,
        const std::vector<float>& target_pos,
        float duration_seconds,
        const std::string& description = "",
        bool use_fixed_gains = true
    );

    void RLControl();
};

