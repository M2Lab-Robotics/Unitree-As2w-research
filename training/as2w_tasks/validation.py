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
    indices = [robot.joint_names.index(name) for name in config["joint_names"]]
    positions = robot.data.default_joint_pos[0, indices].detach().cpu().numpy()
    np.testing.assert_allclose(positions, config["default_dof_pos"], atol=1e-6,
                               err_msg="Engine default pose differs from deployment")
