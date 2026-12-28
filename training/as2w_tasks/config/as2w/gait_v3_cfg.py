"""V3 inherits V2 observations, terrain layout, actuators and task-independent rewards."""

from copy import deepcopy

from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
)
from isaaclab.utils import configclass

from as2w_tasks.mdp import gait_v3

from .gait_v2_cfg import GaitV2EnvCfg
from .robot_config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES


@configclass
class GaitV3EnvCfg(GaitV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = gait_v3.Command
        self.curriculum.terrain_levels = CurriculumTermCfg(func=gait_v3.Curriculum)
        ev = self.events
        ev.randomize_foot_physics_material.mode = "reset"
        ev.randomize_foot_physics_material.func = gait_v3.WheelMaterials
        ev.randomize_joint_parameters.params["asset_cfg"].joint_names = LEG_JOINT_NAMES
        ev.wheel_parameters = deepcopy(ev.randomize_joint_parameters)
        ev.wheel_parameters.params.update(
            asset_cfg=SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            friction_distribution_params=(0.0, 0.01),
        )
        ev.reset_window = EventTermCfg(func=gait_v3.reset_window, mode="reset", params={"probability": 0.5})
        ev.push_robot.func = gait_v3.push
        for key, weight in {
            "flat_stop_anchor": -4.0,
            "stop_pose": -1.0,
            "stop_target": -0.20,
            "stop_slip": -0.40,
            "step_pass": 0.60,
            "step_stall": -1.5,
            "step_spin": -0.20,
        }.items():
            params = {
                "key": key,
                "legs": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
                "wheels": SceneEntityCfg(
                    "robot", body_names=WHEEL_JOINT_NAMES, joint_names=WHEEL_JOINT_NAMES, preserve_order=True
                ),
                "contacts": SceneEntityCfg(
                    "robot_contact_sensor", body_names=WHEEL_JOINT_NAMES, preserve_order=True
                ),
            }
            setattr(self.rewards, key, RewardTermCfg(func=gait_v3.components, weight=weight, params=params))


@configclass
class GaitV3PlayEnvCfg(GaitV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.commands.base_velocity.standing_fraction = 0.0
        self.commands.base_velocity.uphill_forward_prob = 0.0
        self.events.reset_window.params["probability"] = 0.0
        self.events.push_robot = None
        self.curriculum.terrain_levels.params["advance"] = False
        self.observations.policy.enable_corruption = False
        self.viewer.origin_type = "env"
