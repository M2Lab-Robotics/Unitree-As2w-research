// Offline contract tests for the migrated FSM and HG command adapter. No DDS.
#include "rl_sar/rl_context.hpp"
#include "hg_command.hpp"
#include "motion_restore.hpp"
#include <iostream>

using namespace as2w;
int main(int argc,char** argv) {
    try {
        require(argc==4,"Provide policy, config and hardware");
        Policy policy(argv[1],argv[2]);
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
        for (size_t i=41;i<57;++i) require(rl.output.observation[i]==0,"Policy history was not reset at enable");
        step(Input::Gamepad::B); step();
        require(name()=="RLFSMStateGetDown","Return transition failed");
        for (int i=0;i<1200;++i) step();
        require(name()=="RLFSMStatePassive","Return to measured start pose did not finish");
        // Return target is the captured initial pose, not a copied Go2W lying pose.
        for (size_t i=0;i<12;++i) require(std::abs(rl.robot_command.motor_command.q[i]-initial[i])<1e-5,"Return used an unmeasured pose");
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
