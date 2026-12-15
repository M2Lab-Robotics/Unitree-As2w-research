"""Ranges and sampling for AS2W velocity commands."""

import math

from isaaclab.utils import configclass

import as2w_tasks.mdp as mdp


@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandMultiSamplingCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        initial_zero_command_steps=50,
        rel_heading_envs=0.0,
        heading_command=False,
        ranges=mdp.UniformVelocityCommandMultiSamplingCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-math.pi / 4, math.pi / 4),
        ),
    )
