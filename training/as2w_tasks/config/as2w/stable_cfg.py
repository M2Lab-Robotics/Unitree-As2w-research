"""Conservative mixed-terrain curriculum shared by the history and single-frame actors."""
from isaaclab.envs.mdp import action_rate_l2
from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from as2w_tasks.mdp import rough, stable
from .locomotion_env_cfg import _smaller_scene_for_playing
from .robot_config import LEG_JOINT_NAMES
from .rough_cfg import RoughEnvCfg, wheel_params


@configclass
class StableEnvCfg(RoughEnvCfg):
    def _configure_terrain(self):
        super()._configure_terrain()
        gen = self.scene.terrain.terrain_generator
        heights = (0.01, 0.02, 0.03, 0.04, 0.06, 0.08)
        gen.num_rows = len(heights)
        for name in ("wide_up", "narrow_up", "down"):
            gen.sub_terrains[name].heights = heights
        gen.sub_terrains["flat"].proportion = 0.25
        gen.sub_terrains["wide_up"].proportion = 0.15
        gen.sub_terrains["down"].proportion = 0.10
        gen.sub_terrains["blocks"].obstacle_height_range = (0.01, 0.06)
        for name in ("slope", "slope_inv"):
            gen.sub_terrains[name].slope_range = (0.03, 0.14)

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 13.
        self.commands.base_velocity = stable.RouteCommandCfg(
            asset_name="robot", resampling_time_range=(15., 15.), rel_standing_envs=0.,
            ranges=stable.RouteCommandCfg.Ranges(
                lin_vel_x=(0.30, 0.50), lin_vel_y=(0., 0.), ang_vel_z=(0., 0.)))
        self.events.reset_base.params["pose_range"].update(
            z=(-0.04, 0.), roll=(-0.04, 0.04), pitch=(-0.04, 0.04), yaw=(-0.06, 0.06))
        self.events.randomize_reset_joints.params["position_range"] = (0.95, 1.05)
        # TerminationManager evaluates in insertion order. Exclude failures before success.
        del self.terminations.lane_success
        self.terminations.unstable = TerminationTermCfg(
            func=stable.UnstableMotion, params={
                "contacts": wheel_params()["contacts"],
                "legs": SceneEntityCfg("robot_contact_sensor", body_names=[".*_thigh", ".*_calf"]),
                "roll_deg": 15., "pitch_deg": 22., "rate": 3., "duration_s": 0.1,
            })
        self.terminations.lane_success = TerminationTermCfg(func=stable.StableRoute, params=wheel_params())
        self.curriculum.lane = CurriculumTermCfg(
            func=stable.StableCurriculum, params={"advance": True, "passes": 3})
        r = self.rewards
        r.track_lin_vel_x_exp.params["std"] = 0.20
        r.lin_vel_z_l2.weight = -1.0
        r.ang_vel_xy_l2.weight = -0.13
        r.flat_orientation_l2 = None  # terrain-dependent roll/pitch cost below
        r.base_height_l2.weight = -6.
        r.hip_deviation_l2.weight = -0.6
        r.joint_deviation_l2.weight = -0.20
        r.leg_action_l2.weight = -0.006
        r.undesired_contacts.weight = -2.
        r.action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.012)
        r.joint_margin = RewardTermCfg(func=stable.joint_margin, weight=-3., params={
            "legs": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)})
        r.excess_action = RewardTermCfg(func=stable.excess_action, weight=-0.20)
        r.lane_progress.weight = 0.8
        r.lane_clearance.weight = 3.
        r.lane_crossing.weight = 4.
        r.lane_landing.weight = 8.
        r.lane_passed.weight = 300.
        r.lane_failure.weight = -250.
        for field, weight in dict(tilt=-5., overspeed=-4., drift=-1.5, unsupported=-0.8).items():
            setattr(r, "lane_" + field, RewardTermCfg(func=rough.lane_signal, weight=weight, params={"field": field}))


@configclass
class StablePlayEnvCfg(StableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _smaller_scene_for_playing(self)
        self.scene.num_envs = 20
        self.scene.terrain.terrain_generator.num_cols = 20
        self.scene.terrain.max_init_terrain_level = 5
        self.curriculum.lane.params["advance"] = False
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.ranges.lin_vel_x = (0.4, 0.4)
        self.viewer.origin_type = "env"


@configclass
class StableMlpEnvCfg(StableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 0


@configclass
class StableMlpPlayEnvCfg(StablePlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.history_length = 0
