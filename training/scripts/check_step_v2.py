"""Headless integration check. No checkpoint loading or optimization."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]


def check():
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry
    from as2w_tasks.validation import validate_environment
    from as2w_tasks.vec_env import AS2WVecEnvWrapper
    from deploy.common.config import load_config
    from loco_rl.curriculum_checkpoint import collect_curriculum, restore_curriculum

    tasks = ["AS2W-CTS-V2-Step-A0-v0", "AS2W-CTS-V2-Step-A1-v0"]
    configs = [load_cfg_from_registry(name, "env_cfg_entry_point") for name in tasks]
    a0, a1 = [cfg.to_dict() for cfg in configs]
    assert not a0["rewards"]["joint_margin"]["params"].pop("relax_uphill")
    assert a1["rewards"]["joint_margin"]["params"].pop("relax_uphill")
    assert a0 == a1
    for name in (*tasks, "AS2W-CTS-V2-Step-Play-v0", "AS2W-AllTerrain-CTS-v0"):
        assert load_cfg_from_registry(name, "rsl_rl_cfg_entry_point").policy.class_name == "CTSActorCritic"
    from isaaclab_tasks.utils.hydra import hydra_task_config

    @hydra_task_config(tasks[1], "rsl_rl_cfg_entry_point")
    def resolve(env_cfg, runner):
        assert runner.num_steps_per_env == 24
        configs[1] = env_cfg

    resolve()
    cfg = configs[1]
    cfg.seed = 42
    cfg.scene.num_envs = 10
    cfg.scene.terrain.terrain_generator.num_cols = 10
    env = AS2WVecEnvWrapper(gym.make(tasks[1], cfg=cfg))
    try:
        validate_environment(env, load_config())
        sim = env.unwrapped
        cmd = sim.command_manager.get_term("base_velocity")
        assert cmd.flat_envs.sum().item() == 2
        term = sim.curriculum_manager.cfg.terrain_levels.func
        terrain = sim.scene.terrain
        terrain.terrain_levels[[2, 9]] = terrain.terrain_levels.new_tensor([7, 7])
        term.streak[9] = 1
        state = collect_curriculum(env, False)
        terrain.terrain_levels.zero_()
        term.streak.zero_()
        restore_curriculum(env, state, False)
        assert term.streak[9] == 1 and not term.skip_next_update
        count, height = cmd.layout.geometry(terrain.terrain_levels)
        assert count[[2, 9]].tolist() == [1, 3]
        torch.testing.assert_close(height[[2, 9]], height.new_tensor([.12, .12]))
        for _ in range(3):
            obs, reward, _, info = env.step(torch.zeros(10, 16, device=sim.device))
            assert obs.shape == (10, 342) and info["observations"]["critic"].shape == (10, 255)
            assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        sim.episode_length_buf[:] = sim.max_episode_length - 1
        _, _, done, _ = env.step(torch.zeros(10, 16, device=sim.device))
        assert done.bool().all() and not term.streak.any()
        assert term.totals["attempts"].sum().item() == 10
        assert term.by_row[:, :, 0].sum().item() == 8
        assert term.by_row[2, 7, 0].item() == 1 and term.by_row[9, 7, 0].item() == 1
        from loco_rl.runners import OnPolicyRunner
        from loco_rl.cts_metrics import diagnostics

        agent = load_cfg_from_registry(tasks[1], "rsl_rl_cfg_entry_point")
        runner = OnPolicyRunner(env, agent.to_dict(), device=sim.device)
        alg = runner.alg
        alg.role_stats = torch.zeros(2, 3, device=sim.device)
        metrics = diagnostics(alg, sim, False, 0)
        assert sum(metrics[k + "/step/attempts"] for k in ("Teacher", "Student")) == 8
        assert sum(metrics[k + "/step/1x12cm/attempts"] for k in ("Teacher", "Student")) == 1
        assert sum(metrics[k + "/step/3x12cm/attempts"] for k in ("Teacher", "Student")) == 1
        print("STEP_V2_CONTRACT_OK", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        check()
    finally:
        app.close()
