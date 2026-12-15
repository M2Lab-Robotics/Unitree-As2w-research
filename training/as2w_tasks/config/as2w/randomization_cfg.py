"""Dynamics randomization, episode resets and external disturbances."""

import math

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import as2w_tasks.mdp as mdp
from .robot_config import BASE_LINK_NAME


@configclass
class EventCfg:
    randomize_base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "mass_distribution_params": (-1.5, 2.5),
            "operation": "add",
        },
    )
    randomize_foot_physics_material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*foot"),
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.35, 1.1),
            "restitution_range": (0.0, 0.1),
            "make_consistent": True,
            "num_buckets": 4000,
        },
    )
    randomize_rigid_body_inertia = EventTermCfg(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "inertia_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    randomize_com_positions = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "com_range": {
                "x": (-0.03, 0.03),
                "y": (-0.03, 0.03),
                "z": (-0.03, 0.03),
            },
        },
    )
    randomize_joint_parameters = EventTermCfg(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 0.08),
            "armature_distribution_params": (0.002, 0.015),
            "operation": "abs",
        },
    )
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (0.0, 0.15),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.15, 0.15),
                "z": (-0.2, 0.2),
                "roll": (-0.35, 0.35),
                "pitch": (-0.35, 0.35),
                "yaw": (-0.35, 0.35),
            },
        },
    )
    randomize_reset_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.85, 1.15),
            "velocity_range": (0.0, 0.0),
        },
    )
    randomize_apply_external_force_torque = EventTermCfg(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "force_range": (-10.0, 10.0),
            "torque_range": (-10.0, 10.0),
        },
    )
    randomize_actuator_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity_subset,
        mode="interval",
        interval_range_s=(5.0, 9.0),
        params={
            "no_push_ratio": 0.25,
            "velocity_range": {
                "x": (-0.9, 0.9),
                "y": (-0.7, 0.7),
                "z": (0.0, 0.0),
                "roll": (-0.7, 0.7),
                "pitch": (-0.7, 0.7),
                "yaw": (0.0, 0.0),
            },
        },
    )
    sustained_push_robot = EventTermCfg(
        func=mdp.apply_sustained_external_force_torque,
        mode="interval",
        is_global_time=True,
        interval_range_s=(0.02, 0.02),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME]),
            "no_push_ratio": 0.25,
            "duration_range": (0.1, 2.0),
            "cooldown_range": (2.5, 5.5),
            "force_range": ((-80.0, 80.0), (-70.0, 70.0), (-30.0, 30.0)),
            "torque_range": ((-6.0, 6.0), (-6.0, 6.0), (0.0, 0.0)),
        },
    )
