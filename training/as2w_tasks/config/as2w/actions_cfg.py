"""Leg position and wheel velocity targets for AS2W."""

from isaaclab.utils import configclass

import as2w_tasks.mdp as mdp
from .robot_config import DEPLOY_CFG, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES


@configclass
class ActionsCfg:
    leg_joint_pos = mdp.JointPositionLowPassActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINT_NAMES,
        scale={".*_hip": 0.125, ".*_thigh": 0.25, ".*_calf": 0.25},
        use_default_offset=True,
        clip={".*": (-1.0, 1.0)},
        preserve_order=True,
        control_frequency=50.0,
        cut_off_frequency=5.0,
        order=1,
    )
    wheel_joint_vel = mdp.JointVelocityLowPassActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        preserve_order=True,
        scale=5.0,
        use_default_offset=True,
        clip={".*": (-1.0, 1.0)},
        control_frequency=50.0,
        cut_off_frequency=15.0,
        order=1,
    )

    def apply_deployment_settings(self, leg_joint_names, wheel_joint_names):
        leg_count = len(LEG_JOINT_NAMES)
        scales = DEPLOY_CFG["action_scale"]
        cutoffs = DEPLOY_CFG["filter_cutoff_hz"]
        self.leg_joint_pos.scale = dict(zip(leg_joint_names, scales[:leg_count]))
        self.wheel_joint_vel.scale = dict(zip(wheel_joint_names, scales[leg_count:]))
        self.leg_joint_pos.cut_off_frequency = cutoffs[0]
        self.wheel_joint_vel.cut_off_frequency = cutoffs[leg_count]

        # Isaac Lab clips processed joint targets after scaling and offset.
        lower = DEPLOY_CFG["clip_actions_lower"]
        upper = DEPLOY_CFG["clip_actions_upper"]
        offsets = DEPLOY_CFG["default_dof_pos"]
        self.leg_joint_pos.clip = {
            name: (offsets[i] + scales[i] * lower[i], offsets[i] + scales[i] * upper[i])
            for i, name in enumerate(leg_joint_names)
        }
        self.wheel_joint_vel.clip = {
            name: (scales[i] * lower[i], scales[i] * upper[i])
            for i, name in enumerate(wheel_joint_names, start=leg_count)
        }
