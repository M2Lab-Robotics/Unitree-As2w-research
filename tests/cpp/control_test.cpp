// Offline contract tests for the migrated FSM and HG command adapter. No DDS.
#include "rl_sar/rl_context.hpp"
#include "hg_command.hpp"
#include "motion_restore.hpp"
#include <algorithm>
#include <iostream>

using namespace as2w;

template<size_t N>
static std::array<double,N> values(const Json& state, const char* key) {
    const auto& data=state.at(key);
    require(data.is_array() && data.size()==N, std::string("Invalid vector: ")+key);
    for (const auto& v:data) require(v.is_number(), std::string("Invalid element: ")+key);
    return data.get<std::array<double,N>>();
}

// Pure policy replay for Python/C++ equivalence checks. No hardware or FSM required.
static int replay(Policy& policy) {
    const auto states=Json::parse(std::cin);
    require(states.is_array() && !states.empty(), "Expected a non-empty array of states");
    Json outputs=Json::array();
    for (const auto& state:states) {
        if (state.value("reset",false)) policy.reset();
        const auto out=policy.step(values<16>(state,"q"),values<16>(state,"dq"),
                                   values<4>(state,"quaternion"),values<3>(state,"gyro"),
                                   values<3>(state,"command"));
        outputs.push_back({{"observation",out.observation},{"raw_action",out.raw_action},
                           {"q_des",out.q_des},{"dq_des",out.dq_des}});
    }
    std::cout<<outputs.dump()<<'\n';
    return 0;
}

static void check_first_frame(const Policy& policy,const Output& out) {
    require(out.observation.size()==policy.input_size() && policy.input_size()==57*policy.history_frames(),
            "Policy input size mismatch");
    for (size_t i=41;i<57;++i) require(out.observation[i]==0,"Previous action was not reset");
    for (size_t offset=57;offset<out.observation.size();offset+=57)
        require(std::equal(out.observation.begin(),out.observation.begin()+57,out.observation.begin()+offset),
                "First observation was not repeated across all history slots");
}

static void check_history(Policy& policy) {
    Output previous,first;
    for (int t=0;t<10;++t) {
        const auto out=policy.step(policy.default_pos(),Vec16{},Quat{1,0,0,0},Vec3{.1*t,0,0});
        if (!t) {
            check_first_frame(policy,out);
            first=out;
        } else {
            require(out.observation[0]!=previous.observation[0],"Newest observation must come first");
            require(std::equal(out.observation.begin()+57,out.observation.end(),previous.observation.begin()),
                    "Incorrect observation window shift");
        }
        previous=out;
    }
    policy.reset();
    const auto clean=policy.step(policy.default_pos(),Vec16{},Quat{1,0,0,0},Vec3{});
    check_first_frame(policy,clean);
    require(clean.observation==first.observation && clean.q_des==first.q_des && clean.dq_des==first.dq_des,
            "History or filter survived warm-up reset");
    // Deliberately leave the policy dirty to exercise InitRL at the FSM boundary.
    policy.step(policy.default_pos(),Vec16{},Quat{1,0,0,0},Vec3{1.,0,0});
}

int main(int argc,char** argv) {
    try {
        if (argc>1 && std::string(argv[1])=="--json") {
            require(argc==3 || argc==4, "Usage: as2w_control_test --json DIR|policy.onnx [policy.yaml]");
            Policy policy(argv[2],argc==4 ? argv[3] : "");
            return replay(policy);
        }
        require(argc==4,"Provide policy, config and hardware");
        Policy policy(argv[1],argv[2]);
        check_history(policy);
        Json hw=yaml_json(YAML::LoadFile(argv[3]));
        validate_execution(hw,policy.config());
        Mapping mapping(hw);
        RL rl(policy,hw);
        for (size_t i=0;i<16;++i) rl.robot_state.motor_state.q[i]=policy.default_pos()[i]+0.3;
        const auto initial=rl.robot_state.motor_state.q;
        auto step=[&](Input::Gamepad button=Input::Gamepad::None) {
            rl.control.current_gamepad=button;
            rl.StateController(&rl.robot_state,&rl.robot_command);
            rl.control.ClearInput();
        };
        auto name=[&] { return rl.fsm.current_state_->GetStateName(); };
        step();
        const auto damping=vector16(hw,"damping_kd");
        for (size_t i=0;i<16;++i) require(std::abs(rl.robot_command.motor_command.kd[i]-damping[i])<1e-5,"Passive must use checked damping, not Go2W constant");
        rl.hold_current=true; rl.hold_q=initial;
        rl.robot_state.motor_state.q[0]+=0.01;
        step();
        for(size_t i=0;i<16;++i) {
            require(rl.robot_command.motor_command.q[i]==initial[i],"Hold target did not capture initial pose");
            require(rl.robot_command.motor_command.kp[i]==policy.config().at("rl_kp")[i].get<float>(),"Hold uses incorrect gains");
        }
        rl.hold_current=false; rl.robot_state.motor_state.q=initial;
        step(Input::Gamepad::A); step();
        require(name()=="RLFSMStateGetUp","Start transition failed");
        for (int i=0;i<20;++i) step(Input::Gamepad::RB_DPadUp);
        require(name()=="RLFSMStateGetUp" && rl.inferences==0,"Policy enabled before posture settled");
        for (int i=0;i<1200;++i) step();
        require(name()=="RLFSMStateGetUp","GetUp must wait for explicit policy enable");
        for (size_t i=0;i<12;++i) require(std::abs(rl.robot_command.motor_command.q[i]-policy.default_pos()[i])<1e-5,"GetUp target differs from AS2W export");
        step(Input::Gamepad::RB_DPadUp); step();
        require(name()=="RLFSMStateRLLocomotion" && rl.inferences==1,"RL transition/inference failed");
        check_first_frame(policy,rl.output);
        step(Input::Gamepad::B); step();
        require(name()=="RLFSMStateGetDown","Return transition failed");
        for (int i=0;i<1200;++i) step();
        require(name()=="RLFSMStatePassive","Return to measured start pose did not finish");
        // Return target is the captured initial pose, not a copied Go2W lying pose.
        for (size_t i=0;i<12;++i) require(std::abs(rl.robot_command.motor_command.q[i]-initial[i])<1e-5,"Return used an unmeasured pose");
        const auto before=rl.inferences;
        rl.robot_state.imu.gyroscope[0]=.5f;
        step(Input::Gamepad::A); step();
        for (int i=0;i<1200;++i) step();
        step(Input::Gamepad::RB_DPadUp); step();
        require(name()=="RLFSMStateRLLocomotion" && rl.inferences==before+1,"RL re-entry failed");
        check_first_frame(policy,rl.output);
        auto target=rl.robot_command;
        for (size_t i=0;i<16;++i) { target.motor_command.kp[i]=1000; target.motor_command.q[i]=10000; }
        Vec16 torque{};
        auto command=make_torque_command(mapping,hw,rl.robot_state,target,&torque);
        const auto limits=vector16(hw,"torque_limits");
        for (size_t i=0;i<16;++i) {
            const auto& motor=command.motor_cmd()[mapping.indices[i]];
            require(std::abs(torque[i])<=limits[i] && motor.kp()==0 && motor.kd()==0,"Torque cap or SDK gain isolation failed");
            require(std::abs(motor.tau()-mapping.signs[i]*torque[i])<1e-5,"Mapped hardware torque has wrong sign");
        }
        for (size_t i=0;i<35;++i) if (std::find(mapping.indices.begin(),mapping.indices.end(),int(i))==mapping.indices.end()) {
            const auto& motor=command.motor_cmd()[i];
            require(motor.mode()==0 && motor.kp()==0 && motor.kd()==0 && motor.tau()==0,"Unmapped motor was enabled");
        }
        target.motor_command.q[0]=std::numeric_limits<float>::quiet_NaN();
        bool rejected=false;
        try { make_torque_command(mapping,hw,rl.robot_state,target); } catch (const std::exception&) { rejected=true; }
        require(rejected,"Non-finite torque target was accepted");

        // Test make_pd_command with non-trivial indices, mixed signs, and non-zero offsets.
        Json pd_hw=hw;
        pd_hw["motor_indices"]={34,2,19,0,5,6,7,8,9,10,11,12,20,21,22,23};
        pd_hw["motor_signs"]={1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1};
        std::vector<double> pd_offsets(16,0.0);
        for (size_t i=0;i<16;++i) pd_offsets[i]=0.1*(double(i)-7.0);
        pd_hw["position_offsets"]=pd_offsets;
        Mapping pd_map(pd_hw);
        RobotState<float> pd_state;
        pd_state.motor_state.resize(16);
        RobotCommand<float> pd_target;
        pd_target.motor_command.resize(16);
        const auto cfg_kp=vector16(policy.config(),"rl_kp");
        const auto cfg_kd=vector16(policy.config(),"rl_kd");
        for (size_t j=0;j<16;++j) {
            pd_state.motor_state.q[j]=-0.3f+0.05f*float(j);
            pd_state.motor_state.dq[j]=-1.5f+0.2f*float(j);
            pd_target.motor_command.q[j]=0.2f-0.03f*float(j);
            pd_target.motor_command.dq[j]=1.2f-0.15f*float(j);
            pd_target.motor_command.kp[j]=float(cfg_kp[j]);
            pd_target.motor_command.kd[j]=float(cfg_kd[j]);
            pd_target.motor_command.tau[j]=0.0f;
        }
        Vec16 pd_est{};
        auto pd_cmd=make_pd_command(pd_map,pd_hw,pd_state,pd_target,&pd_est);
        for (size_t j=0;j<16;++j) {
            const auto& m=pd_cmd.motor_cmd()[pd_map.indices[j]];
            require(m.mode()==1 && m.tau()==0.0f,"PD command mode or feedforward mismatch");
            require(std::abs(m.kp()-cfg_kp[j])<1e-5 && std::abs(m.kd()-cfg_kd[j])<1e-5,"PD command gains mismatch");
            if (cfg_kp[j]==0.0) {
                require(m.q()==0.0f,"Wheel motor PD q must be 0");
            } else {
                const double expected_q_hw=pd_map.signs[j]*pd_target.motor_command.q[j]+pd_map.offsets[j];
                require(std::abs(m.q()-expected_q_hw)<1e-5,"Leg motor PD mapped q mismatch");
            }
            const double expected_dq_hw=pd_map.signs[j]*pd_target.motor_command.dq[j];
            require(std::abs(m.dq()-expected_dq_hw)<1e-5,"Motor PD mapped dq mismatch");
            const double q_hw=pd_map.signs[j]*pd_state.motor_state.q[j]+pd_map.offsets[j];
            const double dq_hw=pd_map.signs[j]*pd_state.motor_state.dq[j];
            const double tau_from_motor=pd_map.signs[j]*(m.tau()+m.kp()*(m.q()-q_hw)+m.kd()*(m.dq()-dq_hw));
            const double expected_tau=cfg_kp[j]*(pd_target.motor_command.q[j]-pd_state.motor_state.q[j])
                                      +cfg_kd[j]*(pd_target.motor_command.dq[j]-pd_state.motor_state.dq[j]);
            require(std::abs(tau_from_motor-expected_tau)<1e-4,"Motor-side PD equivalence check failed");
        }
        for (size_t i=0;i<35;++i) if (std::find(pd_map.indices.begin(),pd_map.indices.end(),int(i))==pd_map.indices.end()) {
            const auto& motor=pd_cmd.motor_cmd()[i];
            require(motor.mode()==0 && motor.kp()==0 && motor.kd()==0 && motor.tau()==0,"Unmapped motor was enabled in PD mode");
        }
        auto bad_pd_target=pd_target;
        bad_pd_target.motor_command.q[0]=std::numeric_limits<float>::quiet_NaN();
        bool pd_nan_rejected=false;
        try { make_pd_command(pd_map,pd_hw,pd_state,bad_pd_target); } catch (const std::exception&) { pd_nan_rejected=true; }
        require(pd_nan_rejected,"Non-finite PD target was accepted");
        auto neg_kp_target=pd_target;
        neg_kp_target.motor_command.kp[0]=-1.0f;
        bool pd_neg_rejected=false;
        try { make_pd_command(pd_map,pd_hw,pd_state,neg_kp_target); } catch (const std::exception&) { pd_neg_rejected=true; }
        require(pd_neg_rejected,"Negative PD gain was accepted");
        const auto stop=make_damping_command(mapping,hw);
        for (size_t i=0;i<16;++i) {
            const auto& motor=stop.motor_cmd()[mapping.indices[i]];
            require(motor.kp()==0 && motor.tau()==0 && motor.dq()==0 && std::abs(motor.kd()-damping[i])<1e-5,"Invalid damping stop");
        }
        std::array<uint8_t,40> bytes{};
        bytes[2]=1<<2; bytes[3]=1;
        auto remote=decode_remote(bytes);
        require(remote.start && remote.policy && !remote.stop,"Start/A decoding failed");
        bytes[2]=1<<3;
        require(decode_remote(bytes).stop,"Select stop decoding failed");
        struct Switcher {
            int selects=0;
            int CheckMode(std::string& form,std::string& name) { form="1"; name=selects>=2 ? "ai" : ""; return 0; }
            int SelectMode(const std::string& name) { require(name=="ai","Restored wrong original mode"); return ++selects==1 ? 7002 : 3104; }
        } switcher;
        double time=0;
        auto restored=restore_mode(switcher,"ai",[&] { return time; },[&](double wait) { time+=wait; });
        require(restored.at("restore_confirmed")==true && switcher.selects==2,"Busy/timeout restoration failed");
        struct Busy {
            int CheckMode(std::string&,std::string& name) { name=""; return 0; }
            int SelectMode(const std::string&) { return 7002; }
        } busy;
        time=0;
        restored=restore_mode(busy,"ai",[&] { return time; },[&](double wait) { time+=wait; });
        require(restored.at("restore_confirmed")==false && time<=15,"Busy restoration must be bounded");
        MotorFeedbackWatch watch;
        Vec16 stationary{},velocity{};
        require(watch.update(stationary,velocity,0,.1) && watch.update(stationary,velocity,2,.1),"Quiescent feedback was rejected");
        velocity[0]=.2;
        require(watch.update(stationary,velocity,3,.1),"New feedback was rejected");
        require(!watch.update(stationary,velocity,3.2,.1),"Moving frozen feedback was accepted");
        std::cout<<"PASS: migrated FSM gates, measured poses, history reset, torque caps, mapping and damping\n";
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
