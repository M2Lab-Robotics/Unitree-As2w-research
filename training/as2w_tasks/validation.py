"""Check the engine-resolved AS2W contract before learning or replay."""
import numpy as np


def validate_environment(env, config):
    env = env.unwrapped
    if tuple(env.observation_manager.group_obs_dim["policy"]) != (57,):
        raise ValueError("Engine policy observation is not 57-dimensional")
    if list(env.observation_manager.active_terms["policy"]) != config["observations"]:
        raise ValueError("Engine observation term order differs from deployment")
    if list(env.action_manager.active_terms) != ["leg_joint_pos", "wheel_joint_vel"]:
        raise ValueError("Engine action term order differs from the 12-leg/4-wheel contract")
    for name, expected in (("leg_joint_pos", config["joint_names"][:12]),
                           ("wheel_joint_vel", config["joint_names"][12:])):
        actual = env.action_manager.get_term(name)
        if list(actual._joint_names) != expected:
            raise ValueError(f"Engine-resolved joint order differs for {name}")
    if not np.isclose(env.step_dt, config["control_dt"]):
        raise ValueError("Engine policy period differs from deployment")
    robot = env.scene["robot"]
    if set(robot.joint_names) != set(config["joint_names"]):
        raise ValueError("Engine articulation does not contain exactly the configured 16 joints")
    # Isaac Lab 2.2.1 has no public observation get_term_cfg accessor.
    observation_terms = dict(zip(env.observation_manager.active_terms["policy"],
                                 env.observation_manager._group_obs_term_cfgs["policy"]))
    for term in ("dof_pos", "dof_vel"):
        entity = observation_terms[term].params["asset_cfg"]
        selected = (robot.joint_names[entity.joint_ids] if isinstance(entity.joint_ids, slice)
                    else [robot.joint_names[i] for i in entity.joint_ids])
        if selected != config["joint_names"]:
            raise ValueError(f"Engine observation joint order differs for {term}")
    wheel_entity = observation_terms["dof_pos"].params["wheel_asset_cfg"]
    if {robot.joint_names[i] for i in wheel_entity.joint_ids} != set(config["joint_names"][12:]):
        raise ValueError("Engine wheel position masking selects incorrect joints")
    indices = [robot.joint_names.index(name) for name in config["joint_names"]]
    positions = robot.data.default_joint_pos[0, indices].detach().cpu().numpy()
    np.testing.assert_allclose(positions, config["default_dof_pos"], atol=1e-6,
                               err_msg="Engine default pose differs from deployment")
    print("[AS2W] Engine contract verified: 16 joints, 57 observations, 12 leg/4 wheel actions, 50 Hz.")
