"""CTS v2 stage 1. A0 and A1 differ by exactly one reward parameter."""

import isaaclab.terrains as terrain
from isaaclab.envs.mdp import action_rate_l2, bad_orientation, is_terminated
from isaaclab.managers import (CurriculumTermCfg, ObservationTermCfg, RewardTermCfg,
                               SceneEntityCfg, TerminationTermCfg)
from isaaclab.utils import configclass

from as2w_tasks.mdp import all_terrain, stable, step_v2
from as2w_tasks.terrains.step_v2 import HEIGHTS_CM, STAGE_ONE_HEIGHTS, lane_mesh
from .locomotion_env_cfg import HistoryLocomotionEnvCfg, _smaller_scene_for_playing
from .observations_cfg import HistoryObservationsCfg
from .robot_config import CALF_JOINT_NAMES, HIP_JOINT_NAMES, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES


@configclass
class LaneCfg(terrain.SubTerrainBaseCfg):
    function = lane_mesh
    heights: tuple[float, ...] = STAGE_ONE_HEIGHTS
    count: int = 1
    empty: bool = False
    edge: float = .90
    tread: float = .28


def wheel_entities():
    return {key: SceneEntityCfg(name, body_names=WHEEL_JOINT_NAMES, preserve_order=True)
            for key, name in (("wheels", "robot"), ("contacts", "robot_contact_sensor"))}


@configclass
class StepObservations(HistoryObservationsCfg):
    @configclass
    class Critic(HistoryObservationsCfg.VelocityCriticCfg):
        terrain_state = ObservationTermCfg(func=step_v2.terrain_state, params=wheel_entities())

    critic: Critic = Critic()


def configure_rewards(r, relax_uphill):
    """Keep the 5100 reward coefficients fixed across both straight-lane runs."""
    for term, weight in ((r.track_lin_vel_x_exp, 2.), (r.track_lin_vel_y_exp, 1.2),
                         (r.track_ang_vel_z_exp, 1.)):
        term.weight = weight
        term.params["std"] = .28
    r.lin_vel_z_l2.weight = -.8
    r.ang_vel_xy_l2.weight = -.15
    r.flat_orientation_l2.weight = -1.
    r.base_height_l2.weight = -8.
    r.hip_deviation_l2.weight = -.4
    r.joint_deviation_l2.weight = -.15
    r.leg_action_l2.weight = -.004
    r.leg_fore_aft_l2 = None
    r.undesired_contacts.weight = -2.5
    r.stand_still_without_cmd = None
    r.action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-.015)
    r.joint_margin = RewardTermCfg(func=step_v2.joint_margin, weight=-3., params={
        "legs": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES), "relax_uphill": relax_uphill})
    r.excess_action = RewardTermCfg(func=stable.excess_action, weight=-.2)
    r.failure = RewardTermCfg(func=is_terminated, weight=-100.)
    r.role_posture = RewardTermCfg(func=all_terrain.role_posture_l2, weight=-1., params={
        "legs": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)})
    r.flat_upright = RewardTermCfg(func=all_terrain.flat_upright_l2, weight=-2.)
    # No-op on straight lanes (standing_envs is all False); kept to match the 5100 reward table.
    r.standing_motion = RewardTermCfg(func=all_terrain.standing_motion_l2, weight=-2., params={
        "wheels": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)})


@configclass
class StepA0Cfg(HistoryLocomotionEnvCfg):
    observations: StepObservations = StepObservations()

    def _configure_terrain(self):
        ground = self.scene.terrain
        ground.terrain_type = "generator"
        ground.visual_material = None
        ground.max_init_terrain_level = 0
        ground.terrain_generator = terrain.TerrainGeneratorCfg(
            size=(8., 4.), num_rows=len(STAGE_ONE_HEIGHTS), num_cols=100, border_width=4., seed=42,
            curriculum=True, difficulty_range=(0., 1.),
            sub_terrains={
                "empty": LaneCfg(proportion=.2, count=0, empty=True, edge=1.5),
                "single_near": LaneCfg(proportion=.2, count=1, edge=.85),
                "single_far": LaneCfg(proportion=.2, count=1, edge=1.20),
                "triple_near": LaneCfg(proportion=.2, count=3, edge=.85),
                "triple_far": LaneCfg(proportion=.2, count=3, edge=1.20),
            })

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 14.
        self.commands.base_velocity = step_v2.StepCommandCfg(
            asset_name="robot", resampling_time_range=(20., 20.), rel_standing_envs=0.,
            heading_command=False, rel_heading_envs=0.,
            ranges=step_v2.StepCommandCfg.Ranges(
                lin_vel_x=(.25, .75), lin_vel_y=(0., 0.), ang_vel_z=(0., 0.)))
        self.events.reset_base.params["pose_range"].update(
            x=(-.18, .18), y=(-.08, .08), z=(0., .04), roll=(-.05, .05),
            pitch=(-.05, .05), yaw=(-.10, .10))
        self.events.reset_base.params["velocity_range"] = {}
        self.events.randomize_reset_joints.params["position_range"] = (.95, 1.05)
        self.events.push_robot = self.events.sustained_push_robot = None
        self.curriculum.command_x_levels = self.curriculum.command_y_levels = None
        self.curriculum.command_z_levels = None
        self.curriculum.terrain_levels = CurriculumTermCfg(
            func=step_v2.StepCurriculum, params={"advance": True})
        self.terminations.terrain_out_of_bounds = None
        self.terminations.bad_orientation = TerminationTermCfg(func=bad_orientation, params={"limit_angle": .8})
        # A controlled finish truncates the route without a failure penalty.
        self.terminations.lane_success = TerminationTermCfg(
            func=step_v2.LaneSuccess, time_out=True, params={
                **wheel_entities(),
                "hips": SceneEntityCfg("robot", body_names=HIP_JOINT_NAMES, preserve_order=True),
                "calves": SceneEntityCfg("robot", joint_names=CALF_JOINT_NAMES, preserve_order=True)})
        self.terminations.lane_exit = TerminationTermCfg(func=step_v2.outside_lane)
        configure_rewards(self.rewards, relax_uphill=False)


@configclass
class StepA1Cfg(StepA0Cfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_margin.params["relax_uphill"] = True


@configclass
class StepPlayCfg(StepA0Cfg):
    def __post_init__(self):
        super().__post_init__()
        _smaller_scene_for_playing(self)
        self.viewer.origin_type = "env"
        self.observations.policy.enable_corruption = False
        self.curriculum.terrain_levels.params["advance"] = False
        self.fix_lane(1, .12, .28, .5)

    def fix_lane(self, count, height, tread, speed):
        if count not in (0, 1, 3) or not 0 < tread <= .6 or not 0 < speed <= 1.:
            raise ValueError("Invalid lane dimensions or command")
        if count and height not in tuple(h / 100 for h in (*HEIGHTS_CM, 20)):
            raise ValueError("Unsupported test height")
        gen = self.scene.terrain.terrain_generator
        gen.num_rows, gen.num_cols = 1, 10
        gen.sub_terrains = {"test": LaneCfg(proportion=1., count=count, empty=count == 0, edge=1.,
                                            heights=(height if count else .02,), tread=tread)}
        self.commands.base_velocity.ranges.lin_vel_x = (speed, speed)
