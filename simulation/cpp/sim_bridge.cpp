// Native headless MuJoCo/HG bridge. Uses the rl_sar-derived HG CRC adapter.
// Both endpoints are locked to loopback and nonzero DDS domains.
#include "hg_command.hpp"
#include <unitree/robot/channel/channel_publisher.hpp>
#include "channel_receiver.hpp"
#include <unitree/idl/hg/LowState_.hpp>
#include <mujoco/mujoco.h>
#include <chrono>
#include <csignal>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>

using namespace as2w;
using namespace unitree::robot;
using LowState=unitree_hg::msg::dds_::LowState_;
using Clock=std::chrono::steady_clock;
static volatile std::sig_atomic_t interrupted=0;
static double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
template<class T> static uint32_t crc(const T& message) {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T)%4==0);
    std::array<uint32_t,sizeof(T)/4> words{};
    std::memcpy(words.data(),&message,sizeof(message));
    return Crc32Core(words.data(),words.size()-1);
}
static int run(const std::map<std::string,std::string>& args,bool automatic) {
    const Json cfg=yaml_json(YAML::LoadFile(args.at("--config")));
    const Json hw=yaml_json(YAML::LoadFile(args.at("--hardware")));
    require(hw.value("sim_only",false),"Bridge requires sim_only hardware");
    validate_execution(hw,cfg);
    Mapping mapping(hw);
    const std::string iface=args.count("--interface") ? args.at("--interface") : "lo";
    const int domain=args.count("--domain-id") ? std::stoi(args.at("--domain-id")) : 1;
    require(iface=="lo" && domain>0,"Bridge is restricted to lo and a nonzero domain");
    const double duration=args.count("--seconds") ? std::stod(args.at("--seconds")) : 11;
    require(std::isfinite(duration) && duration>0,"Invalid duration");
    const double dt=cfg.at("dt"),settle=hw.at("settle_seconds");
    require(std::isfinite(dt) && dt>0 && dt<=mapping.state_timeout,"Invalid physics period");
    auto scene=args.count("--scene") ? std::filesystem::path(args.at("--scene")) : std::filesystem::path(AS2W_SOURCE_ROOT)/cfg.at("scene").get<std::string>();
    char error[1024]{};
    std::unique_ptr<mjModel,decltype(&mj_deleteModel)> model(mj_loadXML(scene.c_str(),nullptr,error,sizeof(error)),mj_deleteModel);
    require(bool(model),std::string("Cannot load scene: ")+error);
    model->opt.timestep=dt;
    std::unique_ptr<mjData,decltype(&mj_deleteData)> data(mj_makeData(model.get()),mj_deleteData);
    require(bool(data),"Cannot allocate MuJoCo data");
    const int base=mj_name2id(model.get(),mjOBJ_BODY,cfg.at("base_link").get<std::string>().c_str());
    const int root=mj_name2id(model.get(),mjOBJ_JOINT,"root");
    require(base>=0 && root>=0 && model->jnt_type[root]==mjJNT_FREE && model->jnt_bodyid[root]==base,"Expected base_link free root");
    const int root_q=model->jnt_qposadr[root];
    data->qpos[root_q+2]=0.6; data->qpos[root_q+3]=1;
    std::array<int,16> qadr{},dadr{};
    const auto initial=vector16(cfg,"default_dof_pos"),limits=vector16(hw,"torque_limits");
    for (size_t j=0;j<16;++j) {
        const int joint=mj_name2id(model.get(),mjOBJ_JOINT,cfg.at("joint_names").at(j).get<std::string>().c_str());
        require(joint>=0,"Missing configured joint");
        qadr[j]=model->jnt_qposadr[joint]; dadr[j]=model->jnt_dofadr[joint]; data->qpos[qadr[j]]=initial[j];
    }
    mj_forward(model.get(),data.get());
    std::mutex mutex;
    LowCmd latest{};
    bool have_command=false;
    Clock::time_point first{},received{};
    uint64_t rx_commands=0,crc_errors=0,damping_commands=0;
    ChannelFactory::Instance()->Init(domain,iface);
    StateSubscriber<LowCmd> subscriber(hw.at("command_topic").get<std::string>());
    subscriber.InitChannel([&](const void* message) {
        const auto& cmd=*static_cast<const LowCmd*>(message);
        std::lock_guard<std::mutex> lock(mutex);
        if (crc(cmd)!=cmd.crc()) { ++crc_errors; return; }
        latest=cmd; received=Clock::now();
        if (!have_command) first=received;
        have_command=true; ++rx_commands;
        bool damp=true;
        for (int i:mapping.indices) {
            const auto& m=cmd.motor_cmd()[i];
            damp=damp && m.kp()==0 && m.tau()==0 && m.kd()>0;
        }
        if (damp) ++damping_commands;
    },0);
    ChannelPublisher<LowState> publisher(mapping.topic);
    publisher.InitChannel();
    LowState state{};
    std::memset(static_cast<void*>(&state),0,sizeof(state));
    state.mode_pr()=mapping.mode_pr; state.mode_machine()=mapping.mode_machine;
    auto started=Clock::now(),deadline=started,previous=started;
    const auto period=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(dt));
    require(period.count()>0,"Physics period is too short");
    uint64_t steps=0;
    double max_interval=0,max_tilt=0,min_z=1e9;
    std::array<double,3> velocity_sum{};
    std::array<size_t,3> velocity_count{};
    std::string reason="completed";
    std::cout<<"[BRIDGE] Native loopback domain="<<domain<<" physics_dt="<<dt<<std::endl;
    try {
        while (!interrupted && elapsed(started)<duration) {
            const auto now=Clock::now();
            max_interval=std::max(max_interval,std::chrono::duration<double>(now-previous).count()); previous=now;
            require(elapsed(deadline)<=mapping.state_timeout,"Native bridge missed its timing budget");
            LowCmd command{}; bool have;
            Clock::time_point rx,first_rx;
            { std::lock_guard<std::mutex> lock(mutex); command=latest; have=have_command; rx=received; first_rx=first; }
            const double t=have ? elapsed(first_rx) : -1;
            const double enable=0.25+settle+0.35,stop=std::max(enable+1.0,duration-0.6);
            uint16_t buttons=0;
            Vec3 requested{};
            if (automatic && have) {
                if (t>=.25 && t<.5) buttons|=1<<2;
                if (t>=enable && t<enable+.25) buttons|=1<<8;
                if (t>=stop && t<stop+.3) buttons|=1<<3;
                if (t>=enable+.8 && t<enable+2.6) requested[0]=.8;
                else if (t>=enable+2.6 && t<enable+4.2) requested[1]=.3;
                else if (t>=enable+4.2 && t<enable+5.8) requested[2]=.5;
            }
            auto& remote=state.wireless_remote(); remote.fill(0);
            remote[2]=buttons&255; remote[3]=buttons>>8;
            const float lx=-requested[1]/.5,ly=requested[0],rxx=-requested[2]/(std::acos(-1.0)/4);
            std::memcpy(remote.data()+4,&lx,4); std::memcpy(remote.data()+8,&rxx,4); std::memcpy(remote.data()+20,&ly,4);
            ++state.tick();
            mjtNum velocity[6]{};
            mj_objectVelocity(model.get(),data.get(),mjOBJ_XBODY,base,velocity,1);
            for (size_t j=0;j<4;++j) state.imu_state().quaternion()[j]=data->xquat[4*base+j];
            for (size_t j=0;j<3;++j) state.imu_state().gyroscope()[j]=velocity[j];
            mju_zero(data->qfrc_applied,model->nv);
            for (size_t j=0;j<16;++j) {
                const double q=data->qpos[qadr[j]],dq=data->qvel[dadr[j]];
                const double qhw=mapping.offsets[j]+mapping.signs[j]*q,dqhw=mapping.signs[j]*dq;
                auto& motor=state.motor_state()[mapping.indices[j]];
                motor.mode()=hw.at("motor_modes").at(j).get<int>(); motor.q()=qhw; motor.dq()=dqhw;
                double torque;
                if (have && elapsed(rx)<=mapping.state_timeout) {
                    const auto& m=command.motor_cmd()[mapping.indices[j]];
                    require(command.mode_pr()==mapping.mode_pr && command.mode_machine()==mapping.mode_machine,"Unexpected command mode");
                    torque=m.mode() ? mapping.signs[j]*(m.tau()+m.kp()*(m.q()-qhw)+m.kd()*(m.dq()-dqhw)) : 0;
                } else if (have) {
                    torque=-hw.at("damping_kd").at(j).get<double>()*dq;
                } else {
                    torque=(j<12 ? 80*(initial[j]-q)-3*dq : -5*dq);
                }
                require(std::isfinite(torque),"Non-finite command");
                data->qfrc_applied[dadr[j]]=std::clamp(torque,-limits[j],limits[j]);
                motor.tau_est()=mapping.signs[j]*data->qfrc_applied[dadr[j]];
            }
            state.crc()=crc(state); publisher.Write(state);
            mj_step(model.get(),data.get()); mj_forward(model.get(),data.get()); ++steps;
            for (int i=0;i<model->nq;++i) require(std::isfinite(data->qpos[i]),"Non-finite MuJoCo position");
            for (int i=0;i<model->nv;++i) require(std::isfinite(data->qvel[i]),"Non-finite MuJoCo velocity");
            for (int i=0;i<mjNWARNING;++i) require(data->warning[i].number==0,"MuJoCo numerical warning");
            if (automatic && t>=enable+.5 && t<stop) {
                max_tilt=std::max(max_tilt,std::acos(std::clamp(double(data->xmat[9*base+8]),-1.0,1.0))*180/std::acos(-1.0));
                min_z=std::min(min_z,double(data->xpos[3*base+2]));
                int axis=-1;
                if(t>=enable+1.4 && t<enable+2.5) axis=0;
                else if(t>=enable+3.2 && t<enable+4.1) axis=1;
                else if(t>=enable+4.8 && t<enable+5.7) axis=2;
                if(axis>=0) { velocity_sum[axis]+=velocity[axis==2 ? 2 : 3+axis]; ++velocity_count[axis]; }
            }
            deadline+=period; std::this_thread::sleep_until(deadline);
        }
    } catch(const std::exception& e) { reason=e.what(); }
    const double wall=elapsed(started);
    subscriber.CloseChannel(); publisher.CloseChannel();
    Json report={{"reason",reason},{"interface",iface},{"domain_id",domain},{"steps",steps},
        {"wall_seconds",wall},{"simulated_seconds",data->time},{"realtime_factor",data->time/wall},
        {"physics_steps_per_wall_second",steps/wall},{"max_step_interval_ms",max_interval*1000},
        {"rx_cmds",rx_commands},{"crc_errors",crc_errors},{"damping_cmds",damping_commands},
        {"policy_phase_max_tilt_deg",max_tilt},{"policy_phase_min_z",min_z==1e9 ? Json(nullptr) : Json(min_z)},
        {"finite_state",reason=="completed"}};
    for(size_t i=0;i<3;++i) report[std::array<std::string,3>{"mean_fwd_vx","mean_lat_vy","mean_yaw_wz"}[i]]=velocity_count[i] ? Json(velocity_sum[i]/velocity_count[i]) : Json(nullptr);
    std::cout<<"[BRIDGE_SUMMARY] "<<report.dump()<<std::endl;
    return reason=="completed" ? 0 : 1;
}
int main(int argc,char** argv) {
    std::signal(SIGINT,[](int){interrupted=1;}); std::signal(SIGTERM,[](int){interrupted=1;});
    try {
        std::map<std::string,std::string> args; bool automatic=false;
        for(int i=1;i<argc;++i) {
            const std::string key=argv[i];
            if(key=="--auto-sequence") { automatic=true; continue; }
            if(key=="--help") { std::cout<<"as2w_sim_bridge --config policy.yaml --hardware hardware.sim.yaml [--interface lo --domain-id 1 --seconds 11 --auto-sequence --scene scene.xml]\n"; return 0; }
            require(std::set<std::string>{"--config","--hardware","--interface","--domain-id","--seconds","--scene"}.count(key) && i+1<argc,"Unknown or incomplete option: "+key);
            require(!args.count(key),"Duplicated option: "+key); args[key]=argv[++i];
        }
        require(args.count("--config") && args.count("--hardware"),"Provide config and simulation hardware");
        return run(args,automatic);
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
