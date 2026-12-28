"""General locomotion fine-tuning with the existing RoughActorCritic contract."""
import math

import isaaclab.terrains as terrain
from isaaclab.envs.mdp import action_rate_l2, bad_orientation, is_terminated
from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from as2w_tasks.mdp import all_terrain, stable
from .locomotion_env_cfg import HistoryLocomotionEnvCfg, _smaller_scene_for_playing
from .robot_config import LEG_JOINT_NAMES, WHEEL_JOINT_NAMES
from .rough_cfg import RoughObservations


@configclass
class AllTerrainEnvCfg(HistoryLocomotionEnvCfg):
    # Preserve the checkpoint's 342 policy / 255 critic inputs and action mapping.
    observations: RoughObservations = RoughObservations()

    def _configure_terrain(self):
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.visual_material = None
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator = terrain.TerrainGeneratorCfg(
            size=(10., 10.), num_rows=8, num_cols=100, border_width=10., seed=42,
            curriculum=True, horizontal_scale=0.1, vertical_scale=0.005,
            sub_terrains={
                "flat": terrain.MeshPlaneTerrainCfg(proportion=0.45),
                "rough": terrain.HfRandomUniformTerrainCfg(
                    proportion=0.15, noise_range=(-0.025, 0.025), noise_step=0.005,
                    downsampled_scale=0.2),
                "slope": terrain.HfPyramidSlopedTerrainCfg(
                    proportion=0.05, slope_range=(0.02, 0.20), platform_width=1.6),
                "slope_inv": terrain.HfInvertedPyramidSlopedTerrainCfg(
                    proportion=0.05, slope_range=(0.02, 0.20), platform_width=1.6),
                "blocks": terrain.HfDiscreteObstaclesTerrainCfg(
                    proportion=0.10, obstacle_width_range=(0.3, 0.8),
                    obstacle_height_range=(0.01, 0.08), num_obstacles=35, platform_width=1.6),
                "wide_stairs": terrain.MeshPyramidStairsTerrainCfg(
                    proportion=0.06, step_height_range=(0.02, 0.12), step_width=0.42,
                    platform_width=1.6, border_width=0.4),
                "wide_stairs_inv": terrain.MeshInvertedPyramidStairsTerrainCfg(
                    proportion=0.06, step_height_range=(0.02, 0.12), step_width=0.42,
                    platform_width=1.6, border_width=0.4),
                "narrow_stairs": terrain.MeshPyramidStairsTerrainCfg(
                    proportion=0.04, step_height_range=(0.02, 0.10), step_width=0.28,
                    platform_width=1.6, border_width=0.4),
                "narrow_stairs_inv": terrain.MeshInvertedPyramidStairsTerrainCfg(
                    proportion=0.04, step_height_range=(0.02, 0.10), step_width=0.28,
                    platform_width=1.6, border_width=0.4),
            })

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.
        self.commands.base_velocity = all_terrain.BalancedVelocityCommandCfg(
            asset_name="robot", resampling_time_range=(2., 5.), rel_standing_envs=0.,
            heading_command=False, rel_heading_envs=0.,
            ranges=all_terrain.BalancedVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.8, 0.8), lin_vel_y=(-0.35, 0.35), ang_vel_z=(-0.8, 0.8)))
        self.curriculum.command_x_levels = None
        self.curriculum.command_y_levels = None
        self.curriculum.command_z_levels = None
        self.curriculum.terrain_levels = CurriculumTermCfg(func=all_terrain.TrackingTerrainCurriculum)
        self.scene.terrain.terrain_generator.curriculum = True
        self.events.reset_base.params["pose_range"].update(
            x=(-0.1, 0.1), y=(-0.1, 0.1), z=(0., 0.04),
            roll=(-0.05, 0.05), pitch=(-0.05, 0.05), yaw=(-math.pi, math.pi))
        self.events.reset_base.params["velocity_range"] = {}
        self.events.randomize_reset_joints.params["position_range"] = (0.95, 1.05)
        self.events.push_robot.interval_range_s = (8.0, 14.0)
        self.events.push_robot.params["no_push_ratio"] = 0.4
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.4, 0.4), "y": (-0.3, 0.3), "z": (0.0, 0.0),
            "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (0.0, 0.0),
        }
        self.events.sustained_push_robot = None
        self.terminations.terrain_out_of_bounds = TerminationTermCfg(
            func=all_terrain.tile_out_of_bounds, time_out=True)
        self.terminations.bad_orientation = TerminationTermCfg(func=bad_orientation, params={"limit_angle": 0.8})
        r = self.rewards
        r.track_lin_vel_x_exp.weight = 2.
        r.track_lin_vel_y_exp.weight = 1.2
        r.track_ang_vel_z_exp.weight = 1.
        for term in (r.track_lin_vel_x_exp, r.track_lin_vel_y_exp, r.track_ang_vel_z_exp):
            term.params["std"] = 0.28
        r.lin_vel_z_l2.weight = -0.8
        r.ang_vel_xy_l2.weight = -0.15
        r.flat_orientation_l2.weight = -1.0
        r.base_height_l2.weight = -8.
        r.hip_deviation_l2.weight = -0.4
        r.joint_deviation_l2.weight = -0.15
        r.leg_action_l2.weight = -0.004
        r.leg_fore_aft_l2 = None
        r.undesired_contacts.weight = -2.5
        r.stand_still_without_cmd = None
        r.action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.015)
        r.joint_margin = RewardTermCfg(func=stable.joint_margin, weight=-3., params={
            "legs": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)})
        r.excess_action = RewardTermCfg(func=stable.excess_action, weight=-0.2)
        r.failure = RewardTermCfg(func=is_terminated, weight=-100.)
        r.role_posture = RewardTermCfg(func=all_terrain.role_posture_l2, weight=-1., params={
            "legs": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)})
        r.flat_upright = RewardTermCfg(func=all_terrain.flat_upright_l2, weight=-2.)
        r.standing_motion = RewardTermCfg(func=all_terrain.standing_motion_l2, weight=-2., params={
            "wheels": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)})


@configclass
class StairForwardEnvCfg(AllTerrainEnvCfg):
    """Change only the command distribution on ascending stairs."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = all_terrain.StairForwardCommand


@configclass
class FlatStopEnvCfg(AllTerrainEnvCfg):
    """S ablation. Keep posture rewards, command sampling and all weights unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.standing_motion.params["include_flat_stops"] = True


@configclass
class AllTerrainPlayEnvCfg(AllTerrainEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _smaller_scene_for_playing(self)
        self.scene.num_envs = 20
        self.scene.terrain.terrain_generator.num_rows = 4
        self.scene.terrain.terrain_generator.num_cols = 20
        self.scene.terrain.max_init_terrain_level = 3
        self.commands.base_velocity.standing_fraction = 0.0
        self.events.push_robot = None
        self.curriculum.terrain_levels.params["advance"] = False
        self.observations.policy.enable_corruption = False
        self.viewer.origin_type = "env"
