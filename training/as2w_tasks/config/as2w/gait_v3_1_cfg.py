"""Independent cold-start CTS gait task."""

from copy import deepcopy

from isaaclab.utils import configclass

from as2w_tasks.mdp import gait_v3_1

from .gait_v3_cfg import GaitV3EnvCfg, GaitV3PlayEnvCfg


def configure(cfg):
    cfg.commands.base_velocity.class_type = gait_v3_1.Command
    cfg.curriculum.terrain_levels.func = gait_v3_1.Curriculum
    cfg.events.randomize_foot_physics_material.params.update(
        static_friction_range=(0.30, 1.20), dynamic_friction_range=(0.26, 1.10)
    )
    r = cfg.rewards
    for key, weight in (("step_align", -0.10), ("step_pitch", -0.30), ("stop_leg_vel", -0.15)):
        term = deepcopy(r.step_pass)
        term.weight = weight
        setattr(r, key, term)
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
        term.func = gait_v3_1.components
        term.params = dict(deepcopy(r.step_pass.params), key=key)


@configclass
class GaitV31EnvCfg(GaitV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure(self)


@configclass
class GaitV31PlayEnvCfg(GaitV3PlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure(self)
