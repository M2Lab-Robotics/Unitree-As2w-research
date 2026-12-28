/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */
// Adapted from rl_sar 376d42c HG reception and Go2W observation ordering.
// This executable only subscribes and infers. It has no command/control API.
#include "policy.hpp"
#include "hardware.hpp"
#include "channel_receiver.hpp"
#include <unitree/idl/hg/LowState_.hpp>
#include <net/if.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <thread>

using namespace as2w;
using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
static volatile std::sig_atomic_t interrupted=0;
static double seconds(Time a, Time b) { return std::chrono::duration<double>(a-b).count(); }
static double median(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    const size_t n=values.size();
    return n%2 ? values[n/2] : (values[n/2-1]+values[n/2])/2;
}
struct Sample {
    Vec16 q{},dq{};
    Quat quaternion{};
    Vec3 gyro{};
    uint32_t tick=0;
    int mode_machine=0,mode_pr=0;
    Time received;
};
static Sample replay_sample(const Json& row,const Mapping& hw) {
    Sample s;
    auto q=row.at("q_by_sdk_index").get<std::vector<double>>();
    auto dq=row.at("dq_by_sdk_index").get<std::vector<double>>();
    require(q.size()==dq.size(), "Motor position/velocity length mismatch");
    for (size_t j=0;j<16;++j) {
        const auto i=static_cast<size_t>(hw.indices[j]);
        require(i<q.size(), "State lacks configured SDK slot");
        s.q[j]=hw.signs[j]*(q[i]-hw.offsets[j]); s.dq[j]=hw.signs[j]*dq[i];
    }
    auto quat=row.at("quaternion_raw").get<std::vector<double>>();
    auto gyro=row.at("gyroscope_raw").get<std::vector<double>>();
    require(quat.size()==4 && gyro.size()==3,"Invalid IMU dimensions");
    std::copy(quat.begin(),quat.end(),s.quaternion.begin());
    std::copy(gyro.begin(),gyro.end(),s.gyro.begin());
    s.tick=row.value("tick",0u);
    return s;
}
struct StateBuffer {
    std::mutex mutex;
    bool have=false;
    Sample latest;
    uint64_t callbacks=0,updates=0,regressions=0;
    double max_gap=0;
};

static int run(const std::map<std::string,std::string>& args) {
    Policy policy(args.at("--policy"), args.count("--config") ? args.at("--config") : "");
    auto hw_json=yaml_json(YAML::LoadFile(args.at("--hardware")));
    Mapping hw(hw_json);
    const bool live=args.count("--interface");
    const double duration=args.count("--seconds") ? std::stod(args.at("--seconds")) : 15;
    require(std::isfinite(duration) && duration>0, "seconds must be positive and finite");
    Json report={{"mode",live ? "cpp_shadow" : "cpp_replay"},{"reason","completed"},
                 {"history_frames",policy.history_frames()},{"input_size",policy.input_size()},
                 {"commands_published",0},{"actuation_validated",false},
                 {"hardware_verified",hw_json.value("verified",false)},
                 {"policy_sha256",policy.model_hash()},{"config_sha256",policy.config_hash()}};
    std::vector<double> durations,intervals,ages;
    Vec16 leg_min{},leg_max{},wheel_max{};
    uint64_t used_updates=0,reused=0,overruns=0;
    bool have_tick=false;
    uint32_t last_tick=0;
    auto infer=[&](const Sample& sample,bool output_frame) {
        const auto before=Clock::now();
        auto out=policy.step(sample.q,sample.dq,sample.quaternion,sample.gyro);
        const double elapsed=seconds(Clock::now(),before);
        durations.push_back(elapsed*1000);
        for (size_t i=0;i<16;++i) {
            if (durations.size()==1) leg_min[i]=leg_max[i]=out.q_des[i];
            leg_min[i]=std::min(leg_min[i],out.q_des[i]); leg_max[i]=std::max(leg_max[i],out.q_des[i]);
            wheel_max[i]=std::max(wheel_max[i],std::abs(out.dq_des[i]));
        }
        if (output_frame) std::cout << "[FRAME] " << Json({{"tick",sample.tick},{"observation",out.observation},
            {"raw_action",out.raw_action},{"q_des",out.q_des},{"dq_des",out.dq_des}}).dump()<<'\n';
        if (live) require(elapsed<=hw.inference_budget,"Inference time budget exceeded");
    };
    try {
        if (!live) {
            std::ifstream stream(args.at("--replay"));
            require(bool(stream),"Cannot open replay");
            for (std::string line;std::getline(stream,line);) {
                if (interrupted) break;
                auto row=Json::parse(line,nullptr,false);
                if (row.is_object() && row.contains("q_by_sdk_index")) infer(replay_sample(row,hw),true);
            }
        } else {
            const std::string iface=args.at("--interface");
            require(iface!="lo" && if_nametoindex(iface.c_str())!=0,"Select an existing physical robot interface");
            require(!hw_json.value("sim_only",false),"Physical SHADOW rejects sim_only hardware config");
            for (int i=0;i<5;++i) policy.step(policy.default_pos(),Vec16{},Quat{1,0,0,0},Vec3{});
            policy.reset();
            StateBuffer state;
            unitree::robot::ChannelFactory::Instance()->Init(0,iface);
            StateSubscriber<unitree_hg::msg::dds_::LowState_> subscriber(hw.topic);
            subscriber.InitChannel([&](const void* message) {
                const auto& msg=*static_cast<const unitree_hg::msg::dds_::LowState_*>(message);
                const auto now=Clock::now();
                std::lock_guard<std::mutex> lock(state.mutex);
                ++state.callbacks;
                if (state.have && msg.tick()==state.latest.tick) return;
                if (state.have) {
                    state.max_gap=std::max(state.max_gap,seconds(now,state.latest.received));
                    if (uint32_t(msg.tick()-state.latest.tick)>uint32_t(1u<<31)) ++state.regressions;
                }
                auto& s=state.latest;
                s.tick=msg.tick(); s.mode_machine=msg.mode_machine(); s.mode_pr=msg.mode_pr(); s.received=now;
                for (size_t j=0;j<16;++j) {
                    const auto& m=msg.motor_state()[hw.indices[j]];
                    s.q[j]=hw.signs[j]*(m.q()-hw.offsets[j]); s.dq[j]=hw.signs[j]*m.dq();
                }
                for (size_t j=0;j<4;++j) s.quaternion[j]=msg.imu_state().quaternion()[j];
                for (size_t j=0;j<3;++j) s.gyro[j]=msg.imu_state().gyroscope()[j];
                state.have=true; ++state.updates;
            },0);
            const auto waiting=Clock::now();
            while (true) {
                { std::lock_guard<std::mutex> lock(state.mutex); if (state.have) break; }
                if (interrupted) break;
                require(seconds(Clock::now(),waiting)<5,"No HG state received within 5 seconds");
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            const auto started=Clock::now();
            auto deadline=started,previous=started;
            try {
                while (!interrupted && seconds(Clock::now(),started)<duration) {
                    Sample s;
                    { std::lock_guard<std::mutex> lock(state.mutex); s=state.latest; }
                    const auto now=Clock::now();
                    const double age=seconds(now,s.received);
                    ages.push_back(age*1000);
                    require(age<=hw.state_timeout,"Robot state is stale");
                    require(s.mode_machine==hw.mode_machine && s.mode_pr==hw.mode_pr,"Unexpected state mode");
                    if (have_tick) intervals.push_back(seconds(now,previous)*1000);
                    previous=now;
                    if (have_tick && s.tick==last_tick) ++reused; else ++used_updates;
                    have_tick=true; last_tick=s.tick;
                    infer(s,false);
                    deadline+=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(policy.control_dt()));
                    if (Clock::now()>deadline) {
                        ++overruns;
                        deadline=Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(policy.control_dt()));
                    }
                    std::this_thread::sleep_until(deadline);
                }
            } catch (...) { subscriber.CloseChannel(); throw; }
            subscriber.CloseChannel();
            report["elapsed_seconds"]=seconds(Clock::now(),started);
            std::lock_guard<std::mutex> lock(state.mutex);
            report["received_callbacks"]=state.callbacks; report["received_tick_updates"]=state.updates;
            report["tick_regressions"]=state.regressions; report["max_callback_gap_ms"]=state.max_gap*1000;
            report["domain_id"]=0; report["interface"]=iface; report["state_topic"]=hw.topic;
        }
    } catch (const std::exception& e) { report["reason"]=e.what(); }
    if (interrupted) report["reason"]="interrupted";
    report["inferences"]=durations.size(); report["used_tick_updates"]=used_updates;
    report["reused_state_inferences"]=reused; report["deadline_overruns"]=overruns;
    if (!durations.empty()) {
        report["inference_ms_median"]=median(durations); report["inference_ms_max"]=*std::max_element(durations.begin(),durations.end());
        report["leg_target_min_rad"]=std::vector<double>(leg_min.begin(),leg_min.begin()+12);
        report["leg_target_max_rad"]=std::vector<double>(leg_max.begin(),leg_max.begin()+12);
        report["wheel_target_max_abs_rad_s"]=std::vector<double>(wheel_max.begin()+12,wheel_max.end());
    }
    if (!intervals.empty()) { report["policy_interval_ms_median"]=median(intervals); report["policy_interval_ms_max"]=*std::max_element(intervals.begin(),intervals.end()); }
    if (!ages.empty()) report["state_age_ms_max"]=*std::max_element(ages.begin(),ages.end());
    std::cout << "[SUMMARY] " << report.dump()<<std::endl;
    return !durations.empty() && (report["reason"]=="completed" || report["reason"]=="interrupted") ? 0 : 1;
}
int main(int argc,char** argv) {
    std::signal(SIGINT,[](int){interrupted=1;});
    std::signal(SIGTERM,[](int){interrupted=1;});
    try {
        std::map<std::string,std::string> args;
        for (int i=1;i<argc;++i) {
            const std::string key=argv[i];
            if (key=="--help") {
                std::cout<<"as2w_shadow --policy DIR|policy.onnx [--config policy.yaml] --hardware hardware.local.yaml "
                           "(--interface ROBOT_INTERFACE [--seconds 15] | --replay states.jsonl)\n"
                           "Read-only HG domain 0; zero velocity commands; no motor publisher.\n";
                return 0;
            }
            require(std::set<std::string>{"--policy","--config","--hardware","--interface","--seconds","--replay"}.count(key) && i+1<argc,"Unknown or incomplete option: "+key);
            require(!args.count(key),"Duplicated option: "+key); args[key]=argv[++i];
        }
        for (auto key:{"--policy","--hardware"}) require(args.count(key),std::string("Missing ")+key);
        require(args.count("--interface")+args.count("--replay")==1,"Select interface or replay");
        return run(args);
    } catch (const std::exception& e) {
        std::cout<<"[SUMMARY] "<<Json({{"reason",e.what()},{"commands_published",0}}).dump()<<std::endl;
        return 1;
    }
}
