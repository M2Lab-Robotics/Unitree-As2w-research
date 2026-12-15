"""Velocity command curriculum and optional terrain progression."""

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

import as2w_tasks.mdp as mdp


@configclass
class CurriculumCfg:
    velocity_commands = None

    def configure(self, terrain):
        self.command_x_levels = CurriculumTermCfg(
            func=mdp.command_axis_levels_vel,
            params={
                "reward_term_name": "track_lin_vel_x_exp",
                "range_multiplier": (0.1, 1.0),
                "upper_threshold": 0.8,
                "lower_threshold": 0.5,
                "ema_alpha": 0.5,
            },
        )
        self.command_y_levels = CurriculumTermCfg(
            func=mdp.command_axis_levels_vel,
            params={
                "reward_term_name": "track_lin_vel_y_exp",
                "range_multiplier": (0.1, 1.0),
                "upper_threshold": 0.8,
                "lower_threshold": 0.5,
                "ema_alpha": 0.5,
            },
        )
        self.command_z_levels = CurriculumTermCfg(
            func=mdp.command_axis_levels_vel,
            params={
                "reward_term_name": "track_ang_vel_z_exp",
                "range_multiplier": (0.1, 1.0),
                "upper_threshold": 0.8,
                "lower_threshold": 0.5,
                "ema_alpha": 0.5,
            },
        )
        if terrain.terrain_type == "generator":
            self.terrain_levels = CurriculumTermCfg(func=mdp.terrain_levels_vel)

        if getattr(terrain, "terrain_generator", None) is not None:
            terrain.terrain_generator.curriculum = getattr(self, "terrain_levels", None) is not None
