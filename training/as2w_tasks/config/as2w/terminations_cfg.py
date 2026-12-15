"""Episode termination and timeout conditions."""

from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

import as2w_tasks.mdp as mdp
from .robot_config import BASE_LINK_NAME


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    # base_orientation = TerminationTermCfg(
    #     func=mdp.bad_orientation,
    #     params={"asset_cfg": SceneEntityCfg("robot"), "limit_angle": math.pi / 2},
    # )
    # base_height_below_minimum = TerminationTermCfg(
    #     func=mdp.root_height_below_minimum,
    #     params={"asset_cfg": SceneEntityCfg("robot"), "minimum_height": 0.15},
    # )
    base_contact = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("robot_contact_sensor", body_names=[BASE_LINK_NAME]), "threshold": 1.0},
    )
    hip_contact = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("robot_contact_sensor", body_names=".*hip"), "threshold": 1.0},
    )
    terrain_out_of_bounds = TerminationTermCfg(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )
