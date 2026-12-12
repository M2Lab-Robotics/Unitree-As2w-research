/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 * Adapted from rl_sar rl_real_g1.cpp: HG motor mapping and Crc32Core.
 */
#pragma once
#include "hardware.hpp"
#include "rl_sar/rl_context.hpp"
#include <unitree/idl/hg/LowCmd_.hpp>
#include <cstring>
#include <type_traits>

namespace as2w {
inline uint32_t Crc32Core(const uint32_t* ptr,uint32_t len) {
    uint32_t CRC32=0xFFFFFFFF;
    const uint32_t polynomial=0x04c11db7;
    for (uint32_t i=0;i<len;++i) {
        uint32_t xbit=uint32_t(1)<<31;
        const uint32_t data=ptr[i];
        for (uint32_t bits=0;bits<32;++bits) {
            CRC32=(CRC32&0x80000000) ? (CRC32<<1)^polynomial : CRC32<<1;
            if (data&xbit) CRC32^=polynomial;
            xbit>>=1;
        }
    }
    return CRC32;
}
using LowCmd=unitree_hg::msg::dds_::LowCmd_;
inline LowCmd empty_command(const Mapping& hw) {
    static_assert(std::is_trivially_copyable_v<LowCmd> && sizeof(LowCmd)%4==0);
    LowCmd result{};
    // HG CRC covers object padding too. Initialize every byte deterministically.
    std::memset(static_cast<void*>(&result),0,sizeof(result));
    result.mode_pr()=hw.mode_pr; result.mode_machine()=hw.mode_machine;
    return result;
}
inline void finish_crc(LowCmd& command) {
    std::array<uint32_t,sizeof(LowCmd)/4> words{};
    std::memcpy(words.data(),&command,sizeof(command));
    command.crc()=Crc32Core(words.data(),words.size()-1);
}
inline LowCmd make_pd_command(const Mapping& hw,const Json& hardware,
                              const RobotState<float>& state,const RobotCommand<float>& target,
                              Vec16* estimated=nullptr) {
    auto command=empty_command(hw);
    const auto limits=vector16(hardware,"torque_limits");
    const auto modes=hardware.at("motor_modes").get<std::vector<int>>();
    const auto& desired=target.motor_command;
    for (size_t j=0;j<16;++j) {
        const double q_des=desired.q.at(j);
        const double dq_des=desired.dq.at(j);
        const double kp=desired.kp.at(j);
        const double kd=desired.kd.at(j);
        const double tau_ff=desired.tau.at(j);
        require(std::isfinite(q_des) && std::isfinite(dq_des) && std::isfinite(kp) &&
                std::isfinite(kd) && std::isfinite(tau_ff),"Non-finite PD command target");
        require(kp>=0.0 && kd>=0.0,"Negative PD gain");
        const double torque=tau_ff+kp*(q_des-state.motor_state.q.at(j))
                            +kd*(dq_des-state.motor_state.dq.at(j));
        require(std::isfinite(torque),"Non-finite estimated torque");
        auto& motor=command.motor_cmd()[hw.indices[j]];
        motor.mode()=modes[j];
        motor.q()=kp>0.0 ? static_cast<float>(hw.signs[j]*q_des+hw.offsets[j]) : 0.0f;
        motor.dq()=static_cast<float>(hw.signs[j]*dq_des);
        motor.kp()=static_cast<float>(kp);
        motor.kd()=static_cast<float>(kd);
        motor.tau()=static_cast<float>(hw.signs[j]*std::clamp(tau_ff,-limits[j],limits[j]));
        if (estimated) (*estimated)[j]=std::clamp(torque,-limits[j],limits[j]);
    }
    finish_crc(command);
    return command;
}
inline LowCmd make_torque_command(const Mapping& hw,const Json& hardware,
                                 const RobotState<float>& state,const RobotCommand<float>& target,
                                 Vec16* applied=nullptr) {
    auto command=empty_command(hw);
    const auto limits=vector16(hardware,"torque_limits");
    const auto modes=hardware.at("motor_modes").get<std::vector<int>>();
    for (size_t j=0;j<16;++j) {
        const auto& desired=target.motor_command;
        const double torque=desired.tau.at(j)+desired.kp.at(j)*(desired.q.at(j)-state.motor_state.q.at(j))
                            +desired.kd.at(j)*(desired.dq.at(j)-state.motor_state.dq.at(j));
        require(std::isfinite(torque),"Non-finite torque");
        const double limited=std::clamp(torque,-limits[j],limits[j]);
        auto& motor=command.motor_cmd()[hw.indices[j]];
        motor.mode()=modes[j]; motor.tau()=static_cast<float>(hw.signs[j]*limited);
        // All PD is recomputed on the host; zero SDK gains prevent double counting.
        if (applied) (*applied)[j]=limited;
    }
    finish_crc(command);
    return command;
}
inline LowCmd make_damping_command(const Mapping& hw,const Json& hardware) {
    auto command=empty_command(hw);
    const auto kd=vector16(hardware,"damping_kd");
    const auto modes=hardware.at("motor_modes").get<std::vector<int>>();
    for (size_t j=0;j<16;++j) {
        auto& motor=command.motor_cmd()[hw.indices[j]];
        motor.mode()=modes[j]; motor.kd()=kd[j];
    }
    finish_crc(command);
    return command;
}
struct Remote {
    bool start=false,policy=false,stop=false,getdown=false;
    Vec3 velocity{};
};
inline Remote decode_remote(const std::array<uint8_t,40>& bytes) {
    const uint16_t buttons=bytes[2]|(uint16_t(bytes[3])<<8);
    auto read=[&](size_t offset) {
        uint32_t bits=0;
        for (size_t k=0;k<4;++k) bits|=uint32_t(bytes[offset+k])<<(k*8);
        float value;
        std::memcpy(&value,&bits,4);
        require(std::isfinite(value),"Invalid remote controller input");
        return std::abs(value)<0.1f ? 0.0 : std::clamp(double(value),-1.0,1.0);
    };
    Remote result;
    result.start=buttons&(1<<2); result.policy=buttons&(1<<8); result.getdown=buttons&(1<<9);
    result.stop=(buttons&(1<<3)) || ((buttons&(1<<1)) && (buttons&(1<<10)));
    result.velocity={read(20),-read(4)*0.5,-read(8)*std::acos(-1.0)/4};
    return result;
}
}
