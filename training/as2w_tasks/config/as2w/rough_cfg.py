"""Blind forward locomotion on mixed terrain with privileged value observations."""
import isaaclab.terrains as terrain
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import (CurriculumTermCfg, ObservationTermCfg, RewardTermCfg,
                               SceneEntityCfg, TerminationTermCfg)
from isaaclab.utils import configclass

from as2w_tasks.mdp import rough
from as2w_tasks.terrains.custom_terrains_cfg import StraightStairsCfg
from .locomotion_env_cfg import HistoryLocomotionEnvCfg, _smaller_scene_for_playing
from .observations_cfg import HistoryObservationsCfg
from .robot_config import WHEEL_JOINT_NAMES


def wheel_params():
    return {key: SceneEntityCfg(name, body_names=WHEEL_JOINT_NAMES, preserve_order=True)
            for key, name in (("wheels", "robot"), ("contacts", "robot_contact_sensor"))}


@configclass
class RoughObservations(HistoryObservationsCfg):
    @configclass
    class RoughCritic(HistoryObservationsCfg.VelocityCriticCfg):
        terrain_state = ObservationTermCfg(func=rough.terrain_state, params=wheel_params())

    critic: RoughCritic = RoughCritic()


@configclass
class RoughEnvCfg(HistoryLocomotionEnvCfg):
    observations: RoughObservations = RoughObservations()

    def _configure_terrain(self):
        self.scene.terrain.visual_material = None
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator = terrain.TerrainGeneratorCfg(
            size=(8., 4.), num_rows=10, num_cols=80, border_width=4., seed=42,
            curriculum=True, horizontal_scale=0.1, vertical_scale=0.005,
            sub_terrains={
                "flat": terrain.MeshPlaneTerrainCfg(proportion=0.15),
                "rough": terrain.HfRandomUniformTerrainCfg(
                    proportion=0.15, noise_range=(-0.025, 0.025), noise_step=0.005, downsampled_scale=0.2),
                "slope": terrain.HfPyramidSlopedTerrainCfg(proportion=0.05, slope_range=(0.04, 0.25)),
                "slope_inv": terrain.HfInvertedPyramidSlopedTerrainCfg(proportion=0.05, slope_range=(0.04, 0.25)),
                "blocks": terrain.HfDiscreteObstaclesTerrainCfg(
                    proportion=0.10, obstacle_width_range=(0.3, 0.8), obstacle_height_range=(0.01, 0.10),
                    num_obstacles=35),
                "wide_up": StraightStairsCfg(proportion=0.20),
                "narrow_up": StraightStairsCfg(proportion=0.15, tread=0.28),
                "down": StraightStairsCfg(proportion=0.15, direction=-1),
            })

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 9.
        self.commands.base_velocity = UniformVelocityCommandCfg(
            asset_name="robot", resampling_time_range=(10., 10.),
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(0.4, 0.75), lin_vel_y=(0., 0.), ang_vel_z=(0., 0.)))
        self.events.reset_base.params["pose_range"].update(x=(-0.12, 0.12), yaw=(-0.12, 0.12), z=(0., 0.06))
        self.events.reset_base.params["velocity_range"] = {}
        self.events.push_robot = self.events.sustained_push_robot = None
        self.terminations.out_of_lane = TerminationTermCfg(func=rough.lane_failure)
        self.terminations.lane_success = TerminationTermCfg(func=rough.LaneProgress, params=wheel_params())
        self.curriculum.command_x_levels = self.curriculum.command_y_levels = self.curriculum.command_z_levels = None
        self.curriculum.terrain_levels = None
        self.curriculum.lane = CurriculumTermCfg(func=rough.LaneCurriculum, params={"advance": True})
        r = self.rewards
        r.track_lin_vel_x_exp.weight = 2.
        r.track_lin_vel_x_exp.params["std"] = 0.28
        r.track_lin_vel_y_exp.weight = r.track_ang_vel_z_exp.weight = 0.3
        r.lin_vel_z_l2.weight = -0.5
        r.flat_orientation_l2.weight = -0.2
        r.base_height_l2.weight = -2.
        r.joint_deviation_l2.weight = -0.08
        r.leg_action_l2.weight = -0.003
        r.leg_fore_aft_l2 = None
        r.action_rate_l2.weight = -0.005
        # Isaac Lab multiplies weights by 0.02 s. One successful lane pays 8.
        for field, weight in dict(progress=1.2, clearance=8., crossing=8., landing=16.,
                                  stuck=-1., passed=400.).items():
            setattr(r, "lane_" + field, RewardTermCfg(func=rough.lane_signal, weight=weight, params={"field": field}))
        r.lane_failure = RewardTermCfg(func=rough.failed, weight=-150.)


@configclass
class RoughPlayEnvCfg(RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _smaller_scene_for_playing(self)
        self.scene.num_envs = 20
        self.scene.terrain.terrain_generator.num_cols = 20
        self.scene.terrain.max_init_terrain_level = 5
        self.curriculum.lane.params["advance"] = False
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.ranges.lin_vel_x = (0.55, 0.55)
        self.viewer.origin_type = "env"


@configclass
class RoughMlpEnvCfg(RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 0


@configclass
class RoughMlpPlayEnvCfg(RoughPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 0
