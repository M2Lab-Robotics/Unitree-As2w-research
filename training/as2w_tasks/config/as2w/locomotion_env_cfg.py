"""Compose the AS2W training task and its Isaac Lab playback variant."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from as2w_tasks.assets.as2w import AS2W_CFG as Robot_CFG
from as2w_tasks.mdp.single_step import SingleStepCrossing, SingleStepCurriculum, single_step_landing_reward
from .actions_cfg import ActionsCfg
from .commands_cfg import CommandsCfg
from .curriculum_cfg import CurriculumCfg
from .observations_cfg import HistoryObservationsCfg, ObservationsCfg
from .randomization_cfg import EventCfg
from .rewards_cfg import RewardsCfg
from .robot_config import (
    BASE_LINK_NAME, CALF_JOINT_NAMES, DEPLOY_CFG, FOOT_LINK_NAME, HIP_JOINT_NAMES,
    JOINT_NAMES, LEG_JOINT_NAMES, THIGH_JOINT_NAMES, WHEEL_JOINT_NAMES,
)
from .scene_cfg import SINGLE_STEP_TERRAIN_CFG, STAIRS_TERRAIN_CFG, SceneCfg
from .terminations_cfg import TerminationsCfg


def _smaller_scene_for_playing(env_cfg: "LocomotionEnvCfg") -> None:
    env_cfg.scene.num_envs = 50
    env_cfg.scene.env_spacing = 2.5
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 5 * 2**15


@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):

    base_link_name = BASE_LINK_NAME
    foot_link_name = FOOT_LINK_NAME
    leg_joint_names = LEG_JOINT_NAMES
    wheel_joint_names = WHEEL_JOINT_NAMES
    joint_names = JOINT_NAMES

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    viewer = ViewerCfg(
        eye=(5.0, 5.0, 4.0),
        resolution=(1920, 1080),
        lookat=(-2.0, -2.0, 0.0),
        origin_type="world",
        env_index=0,
        asset_name="robot",
    )
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self._configure_terrain()
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.disable_contact_processing = False
        # Keep constant wrench disabled (unobservable for stateless 57-dim MLP); use mass/COM + push_robot instead.
        self.events.randomize_apply_external_force_torque = None
        if self.joint_names != DEPLOY_CFG["joint_names"]:
            raise ValueError("Training and deployment joint order disagree")
        self.actions.apply_deployment_settings(self.leg_joint_names, self.wheel_joint_names)

        # Keep simulation and terrain on the same physics material.
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 1.0
        self.sim.physics_material.friction_combine_mode = "multiply"
        self.sim.physics_material.restitution_combine_mode = "multiply"

        # Contact sensors update every physics step.
        if getattr(self.scene, "robot_contact_sensor", None) is not None:
            self.scene.robot_contact_sensor.update_period = self.sim.dt
        if getattr(self.scene, "contact_forces", None) is not None:
            self.scene.contact_forces.update_period = self.sim.dt
        self.curriculum.configure(self.scene.terrain)
        self._disable_zero_weight_rewards()

    def _configure_terrain(self):
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.visual_material = None
        self.terminations.terrain_out_of_bounds = None

    def _disable_zero_weight_rewards(self):
        for attr in dir(self.rewards):
            if not attr.startswith("__"):
                reward_attr = getattr(self.rewards, attr)
                if not callable(reward_attr) and getattr(reward_attr, "weight", None) == 0:
                    setattr(self.rewards, attr, None)


@configclass
class LocomotionPlayEnvCfg(LocomotionEnvCfg):

    def __post_init__(self) -> None:
        self.scene.num_envs = 20
        super().__post_init__()
        self.scene.robot = Robot_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        _smaller_scene_for_playing(self)

        self.commands.base_velocity.bang_bang_envs = 0.5

        if getattr(self, "curriculum", None) is not None:
            if getattr(self.curriculum, "command_x_levels", None) is not None:
                self.curriculum.command_x_levels.params["range_multiplier"] = (1.0, 1.0)
            if getattr(self.curriculum, "command_y_levels", None) is not None:
                self.curriculum.command_y_levels.params["range_multiplier"] = (1.0, 1.0)
            if getattr(self.curriculum, "command_z_levels", None) is not None:
                self.curriculum.command_z_levels.params["range_multiplier"] = (1.0, 1.0)


@configclass
class HistoryLocomotionEnvCfg(LocomotionEnvCfg):
    observations: HistoryObservationsCfg = HistoryObservationsCfg()


@configclass
class HistoryLocomotionPlayEnvCfg(LocomotionPlayEnvCfg):
    observations: HistoryObservationsCfg = HistoryObservationsCfg()


@configclass
class StairsHistoryLocomotionEnvCfg(HistoryLocomotionEnvCfg):
    def _configure_terrain(self):
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG.copy()
        self.scene.terrain.max_init_terrain_level = 1
        self.scene.terrain.visual_material = None


@configclass
class StairsHistoryLocomotionPlayEnvCfg(StairsHistoryLocomotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _smaller_scene_for_playing(self)
        self.viewer.origin_type = "env"
        self.viewer.lookat = (0.0, 0.0, 0.0)
        terrain = self.scene.terrain
        terrain.max_init_terrain_level = 0
        terrain.terrain_generator.num_rows = 1
        terrain.terrain_generator.num_cols = len(terrain.terrain_generator.sub_terrains)
        terrain.terrain_generator.difficulty_range = (0.5, 0.5)
        # Keep ordered terrain columns for playback and keep each robot on its assigned stairs.
        self.curriculum.terrain_levels = None
        for term in (self.curriculum.command_x_levels, self.curriculum.command_y_levels,
                     self.curriculum.command_z_levels):
            term.params["range_multiplier"] = (1.0, 1.0)


@configclass
class SingleStepHistoryLocomotionEnvCfg(StairsHistoryLocomotionEnvCfg):
    def _configure_terrain(self):
        super()._configure_terrain()
        self.scene.terrain.terrain_generator = SINGLE_STEP_TERRAIN_CFG.copy()
        self.scene.terrain.max_init_terrain_level = 0

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        self.commands.base_velocity = UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.20, 0.35), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0),
            ),
        )
        self.events.reset_base.params["pose_range"]["yaw"] = (-0.1, 0.1)
        self.events.reset_base.params["velocity_range"] = {}
        self.events.push_robot = None
        self.events.sustained_push_robot = None

        self.terminations.step_success = TerminationTermCfg(
            func=SingleStepCrossing,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_JOINT_NAMES, preserve_order=True),
                "sensor_cfg": SceneEntityCfg(
                    "robot_contact_sensor", body_names=WHEEL_JOINT_NAMES, preserve_order=True,
                ),
                "wheel_radius": 0.086,
            },
        )
        self.rewards.step_landing = RewardTermCfg(func=single_step_landing_reward, weight=25.0)
        self.curriculum.command_x_levels = None
        self.curriculum.command_y_levels = None
        self.curriculum.command_z_levels = None
        self.curriculum.terrain_levels = None
        self.curriculum.single_step = CurriculumTermCfg(func=SingleStepCurriculum, params={"advance": True})


@configclass
class SingleStepHistoryLocomotionPlayEnvCfg(SingleStepHistoryLocomotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _smaller_scene_for_playing(self)
        self.scene.terrain.terrain_generator.num_cols = 4
        self.viewer.origin_type = "env"
        self.viewer.lookat = (0.65, 0.0, 0.15)
        self.commands.base_velocity.ranges.lin_vel_x = (0.30, 0.30)
        self.curriculum.single_step.params["advance"] = False
