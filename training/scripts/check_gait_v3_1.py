"""No-gradient Isaac Lab V3.1 integration probe. Does not train or save models."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]


def check():
    import gymnasium as gym
    import torch
    from as2w_tasks.validation import validate_environment
    from as2w_tasks.vec_env import AS2WVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry

    from deploy.common.config import load_config

    task = "AS2W-CTS-V3-1-Gait-v0"
    from isaaclab_tasks.utils.hydra import hydra_task_config

    resolved = []

    @hydra_task_config(task, "rsl_rl_cfg_entry_point")
    def compose(cfg, runner):
        resolved.extend([cfg, runner])

    compose()
    cfg, agent = resolved
    assert agent.algorithm.entropy_coef == 0.005
    load_cfg_from_registry("AS2W-CTS-V3-1-Gait-Play-v0", "env_cfg_entry_point")
    cfg.scene.num_envs = 200
    cfg.observations.policy.enable_corruption = False
    cfg.seed = 42
    cfg.events.reset_window.params["probability"] = 1.0
    env = AS2WVecEnvWrapper(gym.make(task, cfg=cfg))
    try:
        validate_environment(env, load_config())
        sim = env.unwrapped
        cmd = sim.command_manager.get_term("base_velocity")
        w = cmd.window
        assert w.active.sum() == 48
        assert (cmd.vel_command_b[w.active, 0] >= 0.35).all()
        material = sim.event_manager.get_term_cfg("randomize_foot_physics_material").func
        actual = material.asset.root_physx_view.get_material_properties()
        torch.testing.assert_close(actual[:, material.shapes], material.buffer[:, material.shapes])
        print("MATERIALS", material.mu.min().item(), material.mu.max().item(), flush=True)
        assert (material.mu[cmd.flat_envs] <= 0.8).all() and (material.mu[~cmd.flat_envs] >= 0.30).all()
        from as2w_tasks.config.as2w.robot_config import JOINT_NAMES
        from isaaclab.utils.math import quat_from_euler_xyz
        from loco_rl.runners import OnPolicyRunner

        runner = OnPolicyRunner(env, agent.to_dict(), device=sim.device)
        mirror = runner.alg.mirror
        robot = sim.scene["robot"]
        ids = torch.tensor([136, 137], device=sim.device)
        sign = torch.tensor([1.0, -1.0], device=sim.device)
        root = robot.data.default_root_state[ids].clone()
        root[:, :3] = sim.scene.terrain.env_origins[ids]
        root[:, 2] += 0.8
        root[:, 1] += sign * 0.043
        root[:, 3:7] = quat_from_euler_xyz(0.04 * sign, 0.02 * sign.abs(), 0.16 * sign)
        root[:, 7:] = root.new_tensor([0.2, 0.3, 0.1, 0.2, 0.1, 0.4])
        root[1, [8, 10, 12]] *= -1
        cmd.vel_command_b[ids] = root[:, [7, 8, 12]]
        robot.write_root_state_to_sim(root, env_ids=ids)
        joints = robot.find_joints(JOINT_NAMES, preserve_order=True)[0]
        dq = torch.linspace(-0.3, 0.3, 16, device=sim.device)
        pair = torch.stack((dq, mirror(dq)))
        q = robot.data.default_joint_pos[ids].clone()
        q[:, joints] += pair * 0.05
        vel = torch.zeros_like(q)
        vel[:, joints] = pair
        robot.write_joint_state_to_sim(q, vel, env_ids=ids)
        # Clear stale contact forces before sampling the two reflected poses on the same tile.
        separated = root.clone()
        separated[1, 2] += 2
        robot.write_root_state_to_sim(separated, env_ids=ids)
        sim.sim.step(render=False)
        robot.write_root_state_to_sim(root, env_ids=ids)
        robot.write_joint_state_to_sim(q, vel, env_ids=ids)
        sim.sim.forward()
        sim.scene.update(dt=sim.step_dt)
        sim.observation_manager.reset(ids)
        for i in range(6):
            sim.action_manager.action[ids] = pair * (i + 1)
            obs = sim.observation_manager.compute(update_history=True)
        for key in ("policy", "critic"):
            a, b = obs[key][ids]
            print(key, (mirror(a) - b).abs().max(), flush=True)
            torch.testing.assert_close(mirror(a), b, atol=2e-4, rtol=1e-4)
        for i in range(25):
            h, r, _d, _info = env.step(torch.zeros(200, 16, device=sim.device))
            assert h.shape == (200, 342) and torch.isfinite(r).all()
        print("V31_CHECK_OK", cmd.window_stats, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        check()
    finally:
        app.close()
