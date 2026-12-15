"""Active reward terms, weights and parameters for AS2W."""

import math

import isaaclab.envs.mdp.rewards as isaaclab_rewards
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import as2w_tasks.mdp.rewards as custom_rewards
from .robot_config import (
    BASE_LINK_NAME, CALF_JOINT_NAMES, FOOT_LINK_NAME, HIP_JOINT_NAMES,
    LEG_JOINT_NAMES, THIGH_JOINT_NAMES, WHEEL_JOINT_NAMES,
)


@configclass
class RewardsCfg:
    # 速度追踪（收紧 std=0.40 提升对微偏航与前后漂移的敏感度，适度提高 y/yaw 权重）
    track_lin_vel_x_exp = RewardTermCfg(
        func=custom_rewards.custom_track_lin_vel_x_exp,
        weight=0.85,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )
    track_lin_vel_y_exp = RewardTermCfg(
        func=custom_rewards.custom_track_lin_vel_y_exp,
        weight=1.10,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )
    track_ang_vel_z_exp = RewardTermCfg(
        func=custom_rewards.custom_track_ang_vel_z_exp,
        weight=0.95,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )
    # 姿态与角速度（isaaclab 自带）
    lin_vel_z_l2 = RewardTermCfg(func=isaaclab_rewards.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewardTermCfg(func=isaaclab_rewards.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewardTermCfg(func=isaaclab_rewards.flat_orientation_l2, weight=-0.5)
    # 关节力矩/加速度（isaaclab 自带 joint_acc_l2）
    joint_torques_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_torques_l2,
        weight=-2.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES)},
    )
    leg_joint_acc_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    wheel_joint_acc_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_acc_l2,
        weight=-2.5e-9,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )
    wheel_joint_vel_l2 = RewardTermCfg(
        func=isaaclab_rewards.joint_vel_l2,
        weight=-2.5e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)},
    )
    # 高度与接触（isaaclab 自带 base_height_l2, undesired_contacts）
    base_height_l2 = RewardTermCfg(
        func=custom_rewards.custom_base_height_l2,
        weight=-10.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "sensor_cfg": SceneEntityCfg("height_scanner_base"),
            "target_height": 0.40,
            "terrain_height_threshold": (-0.5, 0.5),
        },
    )
    undesired_contacts = RewardTermCfg(
        func=isaaclab_rewards.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[f"^(?!.*{FOOT_LINK_NAME}).*"]),
            "threshold": 0.1,
        },
    )
    action_rate_l2 = RewardTermCfg(
            func=custom_rewards.custom_action_rate_l2_with_clip,
            weight=-0.01,
            params={
                "threshold": 7.0,
            }
        )
    # as2w_tasks/mdp/rewards.py
    stand_still_without_cmd = RewardTermCfg(
        func=custom_rewards.stand_still_without_cmd,
        weight=-0.25,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
        },
    )
    hip_deviation_l2 = RewardTermCfg(
        func=custom_rewards.hip_deviation_l2,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_JOINT_NAMES)},
    )
    joint_deviation_l2 = RewardTermCfg(
        func=custom_rewards.joint_deviation_l2,
        weight=-0.45,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    leg_action_l2 = RewardTermCfg(
        func=custom_rewards.leg_action_l2,
        weight=-0.01,
        params={"action_term_name": "leg_joint_pos"},
    )
    leg_fore_aft_l2 = RewardTermCfg(
        func=custom_rewards.leg_fore_aft_l2,
        weight=-0.6,
        params={
            "thigh_asset_cfg": SceneEntityCfg("robot", joint_names=THIGH_JOINT_NAMES, preserve_order=True),
            "calf_asset_cfg": SceneEntityCfg("robot", joint_names=CALF_JOINT_NAMES, preserve_order=True),
        },
    )
