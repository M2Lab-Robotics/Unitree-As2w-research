"""No-gradient Isaac Lab V3 integration probe. Does not train or save models."""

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

    task = "AS2W-CTS-V3-Gait-v0"
    from isaaclab_tasks.utils.hydra import hydra_task_config

    resolved = []

    @hydra_task_config(task, "rsl_rl_cfg_entry_point")
    def compose(cfg, runner):
        resolved.extend([cfg, runner])

    compose()
    cfg, agent = resolved
    assert agent.algorithm.entropy_coef == 0.003
    load_cfg_from_registry("AS2W-CTS-V3-Gait-Play-v0", "env_cfg_entry_point")
    cfg.scene.num_envs = 100
    cfg.seed = 42
    cfg.events.reset_window.params["probability"] = 1.0
    env = AS2WVecEnvWrapper(gym.make(task, cfg=cfg))
    try:
        validate_environment(env, load_config())
        sim = env.unwrapped
        cmd = sim.command_manager.get_term("base_velocity")
        w = cmd.window
        assert w.active.sum() == 24
        assert (cmd.vel_command_b[w.active, 0] >= 0.35).all()
        material = sim.event_manager.get_term_cfg("randomize_foot_physics_material").func
        actual = material.asset.root_physx_view.get_material_properties()
        torch.testing.assert_close(actual[:, material.shapes], material.buffer[:, material.shapes])
        print("MATERIALS", material.mu.min().item(), material.mu.max().item(), flush=True)
        assert (material.mu[cmd.flat_envs] <= 0.8).all() and (material.mu[~cmd.flat_envs] >= 0.4).all()
        import tempfile

        from as2w_tasks.mdp.v2_events import wheel_centres
        from isaaclab.utils.io import dump_yaml
        from isaaclab.utils.warp import raycast_mesh
        from loco_rl.curriculum_checkpoint import migrate_gait
        from loco_rl.runners import OnPolicyRunner

        from deploy.common.config import load_config

        with tempfile.TemporaryDirectory() as tmp:
            dump_yaml(tmp + "/env.yaml", cfg)
        terrain = sim.scene.terrain
        mesh = next(iter(sim.scene["height_scanner"].meshes.values()))
        positions = []
        expected = []
        for col, edge, width, n in ((68, 0.4, 0.42, 10), (88, 0.68, 0.28, 14)):
            for row in (0, 9):
                origin = terrain.terrain_origins[row, col].cpu().tolist()
                h = -origin[2] / (n + 1)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    for step in (0, 1):
                        for sign in (-1, 1):
                            dist = edge + step * width + sign * 0.005
                            positions.append([origin[0] + dx * dist, origin[1] + dy * dist, 1.0])
                            expected.append(origin[2] + (step + int(sign > 0)) * h)
        points = torch.tensor(positions, device=sim.device)
        dirs = torch.zeros_like(points)
        dirs[:, 2] = -1
        hits = raycast_mesh(points, dirs, mesh)[0]
        torch.testing.assert_close(hits[:, 2], points.new_tensor(expected), rtol=0, atol=0.002)
        print("V3_CHECK rays", len(positions), flush=True)
        ckpt = ROOT / "logs/rsl_rl/cts-v2-gait/2026-12-24_09-31-25_deploy_15k/model_14999.pt"
        saved = torch.load(ckpt, weights_only=True, map_location="cpu")
        term = sim.curriculum_manager.cfg.terrain_levels.func
        migrated = migrate_gait(
            saved["curriculum_state"], term.v2_signature, ckpt.parent / "params/env.yaml", 14999
        )
        assert migrated["world_size"] == 2
        runner = OnPolicyRunner(env, agent.to_dict(), device=sim.device)
        runner.load(str(ckpt), load_optimizer=False)
        policy = runner.alg.actor_critic.eval()
        torch.testing.assert_close(policy.std.cpu(), saved["model_state_dict"]["std"])
        obs, _ = env.get_observations()
        b = sim.reward_manager.get_term_cfg("step_pass").params["wheels"].body_ids
        data = sim.scene["robot"].data
        relative = (
            wheel_centres(data.body_link_pos_w[:, b], data.body_quat_w[:, b]) - terrain.env_origins[:, None]
        )
        gap = w.edge - relative[:, :, :2].abs().amax((1, 2)) - 0.086
        print("V3_CHECK gap", gap[w.active].min().item(), flush=True)
        assert (gap[w.active] > 0).all()
        initial = w.special.clone()
        for i in range(302):
            obs, reward, _, info = env.step(policy(obs).detach())
            assert obs.shape == (100, 342) and info["observations"]["critic"].shape == (100, 255)
            assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        print("V3_CHECK counts", w.first[initial].tolist(), w.passed[initial].tolist(), flush=True)
        assert (w.first[initial] > 0).any()
        assert (w.ticks[initial] <= 300).all()
        sim.episode_length_buf[:] = sim.max_episode_length - 1
        env.step(policy(obs).detach())
        assert w.active.sum() == 24 and not w.ticks.any()
        assert term.counts[1, 0] >= 24
        print("GAIT_V3_CONTRACT_OK", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        check()
    finally:
        app.close()
