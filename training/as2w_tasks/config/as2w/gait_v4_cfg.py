"""Perceptive CTS V4.0a task configs (paired blind A vs ideal scan B)."""

from copy import deepcopy

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass

from as2w_tasks.mdp import gait_v4

from .gait_v3_1_cfg import GaitV31EnvCfg, GaitV31PlayEnvCfg
from .rough_cfg import RoughObservations


@configclass
class PerceptiveObservations(RoughObservations):
    @configclass
    class ScanCfg(ObservationGroupCfg):
        height_valid = ObservationTermCfg(
            func=gait_v4.scan_observation,
            params={"height_offset": 0.4, "clip_limit": 1.0},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    scan: ScanCfg = ScanCfg()


def configure(cfg):
    cfg.observations = PerceptiveObservations()
    # Explicitly lock ordering="xy" => k = 17 * iy + ix.
    cfg.scene.height_scanner.pattern_cfg.ordering = "xy"
    cfg.commands.base_velocity.class_type = gait_v4.Command
    cfg.curriculum.terrain_levels.func = gait_v4.Curriculum
    cfg.events.reset_window.func = gait_v4.reset_window
    cfg.events.reset_window.params = {"probability": 0.5, "reverse_prob": 0.3}
    r = cfg.rewards
    for key in (
        "track_ang_vel_z_exp",
        "flat_stop_anchor",
        "stop_pose",
        "stop_target",
        "stop_slip",
        "step_pass",
        "step_stall",
        "step_spin",
        "step_align",
        "step_pitch",
        "stop_leg_vel",
    ):
        term = getattr(r, key)
        term.func = gait_v4.components
        term.params = dict(deepcopy(r.step_pass.params), key=key)


@configclass
class GaitV4EnvCfg(GaitV31EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure(self)


@configclass
class GaitV4PlayEnvCfg(GaitV31PlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure(self)
        self.observations.policy.enable_corruption = False
        self.observations.scan.enable_corruption = False
        self.events.reset_window.params["probability"] = 0.0
