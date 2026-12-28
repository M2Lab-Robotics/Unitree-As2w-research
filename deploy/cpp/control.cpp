/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * AS2W adaptation of rl_sar rl_real_go2.cpp / rl_real_g1.cpp control flow.
 */
#include "hardware.hpp"
#include "hg_command.hpp"
#include "motion_restore.hpp"
#include <unitree/robot/channel/channel_publisher.hpp>
#include "channel_receiver.hpp"
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <net/if.h>
#include <chrono>
#include <csignal>
#include <iostream>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>

using namespace as2w;
using namespace unitree::robot;
using LowState=unitree_hg::msg::dds_::LowState_;
using Clock=std::chrono::steady_clock;
static volatile std::sig_atomic_t interrupted=0;
static double elapsed(Clock::time_point since) { return std::chrono::duration<double>(Clock::now()-since).count(); }

static int run(const std::map<std::string,std::string>& args,bool sim,bool execute,bool takeover,bool hold_current,bool auto_enter) {
    require(execute,"Use as2w_shadow for read-only inference; command publishing requires --execute");
    require(!takeover || hold_current,"--takeover requires --hold-current to avoid a passive gap");
    // Parse and validate every execution parameter BEFORE opening DDS or any SDK client.
    const Json hw=yaml_json(YAML::LoadFile(args.at("--hardware")));
    Policy policy(args.at("--policy"), args.count("--config") ? args.at("--config") : "");
    const Json& cfg=policy.config();
    validate_execution(hw,cfg);
    const Mapping mapping(hw);
    const auto motor_modes=hw.at("motor_modes").get<std::vector<int>>();
    const std::string iface=args.at("--interface");
    const bool sim_config=hw.value("sim_only",false);
    require(sim ? sim_config : !sim_config,"Simulation-only config and --sim-bridge must be used together");
    int domain=sim ? 1 : 0;
    if (args.count("--domain-id")) domain=std::stoi(args.at("--domain-id"));
    require(sim ? (iface=="lo" && domain>0) : (iface!="lo" && domain==0),"Simulation requires loopback/nonzero domain; physical execution requires domain 0");
    require(if_nametoindex(iface.c_str())!=0,"Network interface does not exist");
    const double duration=args.count("--seconds") ? std::stod(args.at("--seconds")) : 10;
    require(std::isfinite(duration) && duration>=0,"seconds must be non-negative and finite");
    const double policy_duration=args.count("--policy-seconds") ? std::stod(args.at("--policy-seconds")) : duration;
    require(std::isfinite(policy_duration) && policy_duration>=0,"policy-seconds must be non-negative and finite");
    const std::string source=args.count("--command-source") ? args.at("--command-source") : "zero";
    require(source=="zero" || source=="remote","Invalid command source");
    const std::string control_mode=args.count("--control-mode") ? args.at("--control-mode") : "pd";
    require(control_mode=="pd" || control_mode=="tau","Invalid control mode");
    std::ofstream trace;
    if (args.count("--trace")) {
        trace.open(args.at("--trace"));
        require(bool(trace),"Cannot open trial trace file");
    }
    for (int i=0;i<5;++i) policy.step(policy.default_pos(),Vec16{},Quat{1,0,0,0},Vec3{});
    policy.reset();
    RL rl(policy,hw);
    rl.hold_current=hold_current;
    const double dt=cfg.at("dt");
    const auto period=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(dt));
    std::mutex mutex;
    LowState latest;
    bool have_state=false;
    uint64_t callbacks=0,updates=0,regressions=0;
    Clock::time_point received{};
    bool recovery_phase=false;
    Clock::time_point recovery_started{},last_recovery_sample{};
    std::vector<std::pair<double,LowState>> recovery_samples;
    recovery_samples.reserve(1500);
    ChannelFactory::Instance()->Init(domain,iface);
    StateSubscriber<LowState> subscriber(mapping.topic);
    subscriber.InitChannel([&](const void* message) {
        const auto& msg=*static_cast<const LowState*>(message);
        std::lock_guard<std::mutex> lock(mutex);
        ++callbacks;
        if (!have_state || latest.tick()!=msg.tick()) {
            if (have_state && uint32_t(msg.tick()-latest.tick())>uint32_t(1u<<31)) ++regressions;
            latest=msg; received=Clock::now(); have_state=true; ++updates;
            if(recovery_phase && elapsed(last_recovery_sample)>=0.02 && recovery_samples.size()<1500) {
                recovery_samples.emplace_back(elapsed(recovery_started),msg);
                last_recovery_sample=Clock::now();
            }
        }
    },0);
    std::unique_ptr<ChannelPublisher<LowCmd>> publisher;
    std::unique_ptr<b2::MotionSwitcherClient> switcher;
    std::string original_mode;
    bool release_attempted=false,owns_control=sim;
    bool motor_feedback_fault=false;
    MotorFeedbackWatch motor_watch;
    const auto feedback_epoch=Clock::now();
    auto check_motors=[&](const LowState& state) {
        try { validate_motor_modes(state,mapping,motor_modes); }
        catch(...) { motor_feedback_fault=true; throw; }
        Vec16 q{},dq{};
        for(size_t j=0;j<16;++j) {
            const auto& motor=state.motor_state()[mapping.indices[j]];
            q[j]=motor.q(); dq[j]=motor.dq();
        }
        if(!motor_watch.update(q,dq,elapsed(feedback_epoch),mapping.state_timeout)) {
            motor_feedback_fault=true;
            throw std::runtime_error("Motor feedback frozen while reporting motion");
        }
    };
    Json report={{"sim_bridge",sim},{"domain_id",domain},{"interface",iface},
                 {"history_frames",policy.history_frames()},{"input_size",policy.input_size()},
                 {"control_mode",control_mode},{"auto_enter",auto_enter},
                 {"reason","completed"},{"published_cmds",0},{"damping_cmds",0},
                 {"started_settle",false},{"policy_enabled",false},{"stopped_by_select",false}};
    Vec16 max_torque{};
    size_t published=0,damping=0;
    size_t traced_inferences=0,trace_frames=0;
    Clock::time_point last_trace{};
    double max_age=0,max_lateness=0,max_interval=0,max_tilt=0;
    std::set<std::string> states;
    Clock::time_point policy_started{};
    try {
        auto waiting=Clock::now();
        Clock::time_point stable_since{};
        while (true) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                bool ready=have_state;
                if(ready) check_motors(latest);
                if(ready && hold_current) {
                    ready=elapsed(received)<=mapping.state_timeout;
                    for(int index:mapping.indices) {
                        const auto& motor=latest.motor_state()[index];
                        ready=ready && std::isfinite(motor.q()) && std::isfinite(motor.dq()) && std::abs(motor.dq())<1.0;
                    }
                    if(!ready) stable_since={};
                    else if(stable_since==Clock::time_point{}) stable_since=Clock::now();
                    ready=ready && elapsed(stable_since)>=0.1;
                }
                if(ready) break;
            }
            require(!interrupted,"Interrupted before state reception");
            require(elapsed(waiting)<5,"No state received");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            require(elapsed(received)<=mapping.state_timeout,"Initial robot state is stale");
            require(latest.mode_machine()==mapping.mode_machine && latest.mode_pr()==mapping.mode_pr,"Unexpected initial robot mode");
            if (hold_current) for (size_t j=0;j<16;++j) {
                const auto& motor=latest.motor_state()[mapping.indices[j]];
                const double q=mapping.signs[j]*(motor.q()-mapping.offsets[j]);
                require(std::isfinite(q) && std::isfinite(motor.dq()) && std::abs(motor.dq())<1.0,"Hold takeover requires a stationary finite initial pose");
                rl.hold_q.push_back(q);
            }
        }
        if (!sim) {
            switcher=std::make_unique<b2::MotionSwitcherClient>();
            switcher->SetTimeout(3.0f); switcher->Init();
            std::string form,name;
            require(switcher->CheckMode(form,name)==0,"Cannot query manufacturer control mode");
            if(takeover) {
                require(!name.empty(),"No original manufacturer mode to restore; use the saved recovery procedure");
                original_mode=name; report["original_mode"]=name;
            } else {
                require(name.empty(),"Manufacturer controller must be released or use explicit --takeover --hold-current");
                owns_control=true;
            }
        }
        publisher=std::make_unique<ChannelPublisher<LowCmd>>(hw.at("command_topic").get<std::string>());
        publisher->InitChannel();
        // Recheck after RPC/channel setup and before the first ownership-changing call.
        {
            std::lock_guard<std::mutex> lock(mutex);
            require(elapsed(received)<=mapping.state_timeout,"Robot state became stale during setup");
            require(!decode_remote(latest.wireless_remote()).stop,"Remote stop is active before takeover");
            require(latest.mode_machine()==mapping.mode_machine && latest.mode_pr()==mapping.mode_pr,"Unexpected mode before takeover");
            check_motors(latest);
            double norm=0;
            for(float value:latest.imu_state().quaternion()) { require(std::isfinite(value),"Invalid initial IMU"); norm+=double(value)*value; }
            require(norm>=1e-12 && std::isfinite(norm),"Invalid initial IMU");
            const auto& q=latest.imu_state().quaternion();
            const double tilt=std::acos(std::clamp(1.0-2.0*(double(q[1])*q[1]+double(q[2])*q[2])/norm,-1.0,1.0))*180/std::acos(-1.0);
            require(sim || tilt<15.0,"Initial body tilt exceeded 15 degrees");
            for(float value:latest.imu_state().gyroscope()) require(std::isfinite(value),"Invalid initial IMU");
            if(hold_current) for(size_t j=0;j<16;++j) {
                const auto& motor=latest.motor_state()[mapping.indices[j]];
                require(std::isfinite(motor.q()) && std::isfinite(motor.dq()) && std::abs(motor.dq())<1.0,"Robot moved during takeover setup");
                rl.hold_q[j]=mapping.signs[j]*(motor.q()-mapping.offsets[j]);
            }
        }
        if (!sim && takeover) {
            release_attempted=true;
            const auto release_started=Clock::now();
            const int code=switcher->ReleaseMode();
            report["release_ms"]=elapsed(release_started)*1000;
            report["release_code"]=code;
            require(code==0,"Manufacturer release failed; attempting restore");
            owns_control=true;
        }
        auto started=Clock::now(),deadline=started,previous=started;
        auto state_entered=started;
        std::string timed_state;
        while (!interrupted && (duration==0.0 || elapsed(started)<duration)) {
            const double interval=elapsed(previous);
            max_interval=std::max(max_interval,interval);
            require(interval<=mapping.state_timeout,"Control loop interval exceeded its timing budget");
            previous=Clock::now();
            const double late=std::max(0.0,elapsed(deadline));
            max_lateness=std::max(max_lateness,late);
            require(late<=mapping.state_timeout,"Control loop missed its timing budget");
            LowState state;
            Clock::time_point rx;
            {
                std::lock_guard<std::mutex> lock(mutex);
                require(regressions==0,"Robot tick regressed or reset");
                state=latest; rx=received;
            }
            const double age=elapsed(rx); max_age=std::max(max_age,age);
            require(age<=mapping.state_timeout,"Robot state is stale");
            require(state.mode_machine()==mapping.mode_machine && state.mode_pr()==mapping.mode_pr,"Unexpected robot mode");
            check_motors(state);
            for (size_t j=0;j<16;++j) {
                const auto& m=state.motor_state()[mapping.indices[j]];
                const double q=mapping.signs[j]*(m.q()-mapping.offsets[j]);
                const double dq=mapping.signs[j]*m.dq();
                require(std::isfinite(q) && std::isfinite(dq),"Non-finite motor state");
                rl.robot_state.motor_state.q[j]=q; rl.robot_state.motor_state.dq[j]=dq;
            }
            double norm=0;
            for (size_t j=0;j<4;++j) {
                const float value=state.imu_state().quaternion()[j];
                require(std::isfinite(value),"Invalid IMU quaternion");
                rl.robot_state.imu.quaternion[j]=value; norm+=double(value)*value;
            }
            require(norm>=1e-12 && std::isfinite(norm),"Invalid IMU quaternion");
            const auto& quat=rl.robot_state.imu.quaternion;
            const double tilt=std::acos(std::clamp(1.0-2.0*(double(quat[1])*quat[1]+double(quat[2])*quat[2])/norm,-1.0,1.0))*180/std::acos(-1.0);
            max_tilt=std::max(max_tilt,tilt);
            require(sim || tilt<30.0,"Body tilt exceeded 30 degrees");
            for (size_t j=0;j<3;++j) {
                const float value=state.imu_state().gyroscope()[j];
                require(std::isfinite(value),"Invalid IMU angular velocity");
                rl.robot_state.imu.gyroscope[j]=value;
            }
            const auto remote=decode_remote(state.wireless_remote());
            if (remote.stop) { report["stopped_by_select"]=true; break; }
            // Keep the upstream state transitions; adapt the button bindings to Start/A/B/Select.
            if (remote.start) rl.control.current_gamepad=Input::Gamepad::A;
            if (remote.policy) rl.control.current_gamepad=Input::Gamepad::RB_DPadUp;
            if (remote.getdown) rl.control.current_gamepad=Input::Gamepad::B;
            if (auto_enter && !report["policy_enabled"].get<bool>()) {
                const auto cur=rl.fsm.current_state_->GetStateName();
                if (cur=="RLFSMStatePassive" && !report["started_settle"].get<bool>())
                    rl.control.current_gamepad=Input::Gamepad::A;
                else if (cur=="RLFSMStateGetUp")
                    rl.control.current_gamepad=Input::Gamepad::RB_DPadUp;
            }
            const Vec3 velocity=source=="remote" ? remote.velocity : Vec3{};
            rl.control.x=velocity[0]; rl.control.y=velocity[1]; rl.control.yaw=velocity[2];
            rl.StateController(&rl.robot_state,&rl.robot_command);
            rl.control.ClearInput();
            const auto name=rl.fsm.current_state_->GetStateName();
            states.insert(name);
            if(name!=timed_state) { timed_state=name; state_entered=Clock::now(); }
            // A long --seconds value must not become a long powered operator wait.
            const double idle_limit=name=="RLFSMStatePassive" ? 2.0 :
                (name=="RLFSMStateGetUp" ? hw.at("settle_seconds").get<double>()+2.0 : 0.0);
            if(idle_limit>0)
                require(elapsed(state_entered)<idle_limit,"Operator wait timed out in "+name);
            if (name=="RLFSMStateGetUp") report["started_settle"]=true;
            if (name=="RLFSMStateRLLocomotion") {
                report["policy_enabled"]=true;
                if (policy_started==Clock::time_point{}) policy_started=Clock::now();
            }
            Vec16 torque{};
            auto command=control_mode=="pd"
                ? make_pd_command(mapping,hw,rl.robot_state,rl.robot_command,&torque)
                : make_torque_command(mapping,hw,rl.robot_state,rl.robot_command,&torque);
            require(elapsed(rx)<=mapping.state_timeout,"Robot state became stale before command write");
            require(publisher->Write(command),"DDS command write failed");
            ++published;
            if (trace.is_open() && (rl.inferences>traced_inferences || elapsed(last_trace)>=0.02)) {
                trace<<Json({{"phase","control"},{"elapsed_seconds",elapsed(started)},{"tick",state.tick()},{"fsm_state",name},
                    {"q",rl.robot_state.motor_state.q},{"dq",rl.robot_state.motor_state.dq},
                    {"quaternion",rl.robot_state.imu.quaternion},{"gyro",rl.robot_state.imu.gyroscope},
                    {"observation",rl.output.observation},{"raw_action",rl.output.raw_action},
                    {"q_des",rl.robot_command.motor_command.q},{"dq_des",rl.robot_command.motor_command.dq},
                    {"torque",torque}}).dump()<<'\n';
                require(bool(trace),"Trial trace write failed");
                traced_inferences=rl.inferences;
                ++trace_frames; last_trace=Clock::now();
            }
            for (size_t j=0;j<16;++j) max_torque[j]=std::max(max_torque[j],std::abs(torque[j]));
            if (policy_duration>0.0 && policy_started!=Clock::time_point{} && elapsed(policy_started)>=policy_duration) {
                report["reason"]="policy_duration_reached";
                break;
            }
            deadline+=period;
            // Do not burst-send commands to catch up after scheduler jitter.
            if (Clock::now()>deadline) deadline=Clock::now()+period;
            std::this_thread::sleep_until(deadline);
        }
        report["elapsed_seconds"]=elapsed(started);
    } catch (const std::exception& error) { report["reason"]=error.what(); }
    if(trace.is_open()) {
        std::lock_guard<std::mutex> lock(mutex);
        recovery_started=Clock::now(); recovery_phase=true;
    }
    // Best effort only: robot-side watchdog and physical stop remain required on hardware.
    if (publisher && owns_control && !motor_feedback_fault) {
        try {
            auto command=make_damping_command(mapping,hw);
            for (int i=0;i<5;++i) {
                if (publisher->Write(command)) { ++published; ++damping; }
                std::this_thread::sleep_for(period);
            }
        } catch (const std::exception& error) {
            report["damping_error"]=error.what();
        }
    }
    if(publisher) {
        try { publisher->CloseChannel(); }
        catch(const std::exception& error) { report["publisher_close_error"]=error.what(); }
    }
    if(release_attempted && motor_feedback_fault) {
        report["restore_skipped"]="motor_feedback_fault_requires_operator_recovery";
        report["restore_confirmed"]=false;
    }
    if(release_attempted && switcher && !original_mode.empty() && !motor_feedback_fault) {
        try {
            const auto epoch=Clock::now();
            const auto restored=restore_mode(*switcher,original_mode,[&] { return elapsed(epoch); },
                [](double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); });
            report.update(restored);
            if(!report["restore_confirmed"].get<bool>()) report["reason"]="manufacturer_restore_unconfirmed";
        } catch(const std::exception& error) { report["restore_error"]=error.what(); report["reason"]="manufacturer_restore_failed"; }
    }
    // Keep receiving briefly after restoration; a mode match does not prove support.
    if(!sim && release_attempted && trace.is_open()) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        report["post_restore_observation_seconds"]=2;
    }
    subscriber.CloseChannel();
    Json final_modes=Json::array(),final_status=Json::array();
    for(int i:mapping.indices) {
        final_modes.push_back(latest.motor_state()[i].mode());
        final_status.push_back(latest.motor_state()[i].motorstate());
    }
    report["final_motor_modes"]=final_modes; report["final_motor_status"]=final_status;
    report["motor_feedback_fault"]=motor_feedback_fault;
    for(const auto& sample:recovery_samples) {
        const auto& state=sample.second;
        Vec16 q{},dq{};
        for(size_t j=0;j<16;++j) {
            const auto& motor=state.motor_state()[mapping.indices[j]];
            q[j]=mapping.signs[j]*(motor.q()-mapping.offsets[j]); dq[j]=mapping.signs[j]*motor.dq();
        }
        trace<<Json({{"phase","recovery"},{"seconds_after_control",sample.first},{"tick",state.tick()},
            {"q",q},{"dq",dq},{"quaternion",state.imu_state().quaternion()},{"gyro",state.imu_state().gyroscope()}}).dump()<<'\n';
    }
    report["published_cmds"]=published; report["damping_cmds"]=damping;
    report["inferred_steps"]=rl.inferences; report["max_inference_ms"]=rl.max_inference_ms;
    report["max_policy_interval_ms"]=rl.max_policy_interval_ms;
    report["max_state_age_ms"]=max_age*1000; report["max_control_lateness_ms"]=max_lateness*1000;
    report["max_control_interval_ms"]=max_interval*1000;
    report["max_body_tilt_degrees"]=max_tilt;
    report["max_abs_torque"]=max_torque; report["states"]=states;
    report["policy_seconds_limit"]=policy_duration;
    report["operator_wait_limit_seconds"]=2.0;
    report["trace_control_frames"]=trace_frames;
    report["trace_recovery_frames"]=recovery_samples.size();
    report["trace_frames"]=trace_frames+recovery_samples.size();
    report["hold_current"]=hold_current;
    report["rx_callbacks"]=callbacks; report["rx_tick_updates"]=updates;
    report["tick_regressions"]=regressions;
    if (interrupted && report["reason"]=="completed") report["reason"]="interrupted";
    std::cout<<"[SUMMARY] "<<report.dump()<<std::endl;
    return report["reason"]=="completed" || report["reason"]=="interrupted" || report["reason"]=="policy_duration_reached" ? 0 : 1;
}
int main(int argc,char** argv) {
    std::signal(SIGINT,[](int){interrupted=1;});
    std::signal(SIGTERM,[](int){interrupted=1;});
    try {
        std::map<std::string,std::string> args;
        bool sim=false,execute=false,takeover=false,hold_current=false,auto_enter=false;
        for (int i=1;i<argc;++i) {
            const std::string key=argv[i];
            if (key=="--sim-bridge") { sim=true; continue; }
            if (key=="--execute") { execute=true; continue; }
            if (key=="--takeover") { takeover=true; continue; }
            if (key=="--hold-current") { hold_current=true; continue; }
            if (key=="--auto-enter") { auto_enter=true; continue; }
            if (key=="--help") {
                std::cout<<"as2w_control --policy DIR|policy.onnx [--config policy.yaml] --hardware hardware.yaml --interface IFACE --execute [--control-mode pd|tau] [--auto-enter] [--sim-bridge --domain-id 1] [--takeover --hold-current] [--seconds 10] [--policy-seconds 1] [--trace trial.jsonl] [--command-source zero|remote]\n";
                return 0;
            }
            require(std::set<std::string>{"--policy","--config","--hardware","--interface","--domain-id","--seconds","--policy-seconds","--trace","--command-source","--control-mode"}.count(key) && i+1<argc,"Unknown or incomplete option: "+key);
            require(!args.count(key),"Duplicated option: "+key); args[key]=argv[++i];
        }
        for (auto key:{"--policy","--hardware","--interface"}) require(args.count(key),std::string("Missing ")+key);
        return run(args,sim,execute,takeover,hold_current,auto_enter);
    } catch (const std::exception& error) {
        std::cout<<"[SUMMARY] "<<Json({{"reason",error.what()},{"published_cmds",0}}).dump()<<std::endl;
        return 1;
    }
}
