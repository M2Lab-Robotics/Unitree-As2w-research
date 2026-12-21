"""Run one complete, fixed-speed route per replica and report stability by terrain."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--height-cm", type=int, choices=(1, 2, 3, 4, 6, 8), default=4)
    parser.add_argument("--num-envs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_envs < 20 or args.num_envs % 20:
        parser.error("Use a positive multiple of 20 to cover every terrain.")
    app = AppLauncher(headless=True, device="cuda:0").app
    env = None
    try:
        import gymnasium as gym
        import torch
        from as2w_tasks.config.as2w.stable_cfg import StableMlpPlayEnvCfg, StablePlayEnvCfg
        from as2w_tasks.config.as2w.agents.rsl_rl_ppo_cfg import LocomotionPPORunnerCfg, RoughRunnerCfg
        from as2w_tasks.validation import validate_environment
        from as2w_tasks.vec_env import AS2WVecEnvWrapper
        from deploy.common.config import load_config
        from loco_rl.runners import OnPolicyRunner

        snapshot = load_config(args.checkpoint.parent / "params/deploy.yaml")
        if snapshot != load_config():
            raise ValueError("Checkpoint deployment parameters differ from this checkout")
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        history = "encoder.0.weight" in weights
        cfg = StablePlayEnvCfg() if history else StableMlpPlayEnvCfg()
        agent = RoughRunnerCfg() if history else LocomotionPPORunnerCfg()
        task = "AS2W-Stable-HIM-Play-v0" if history else "AS2W-Stable-MLP-Play-v0"
        cfg.seed = args.seed
        cfg.scene.num_envs = args.num_envs
        gen = cfg.scene.terrain.terrain_generator
        # One row fixes the height and keeps the physical mesh and scoring in sync.
        heights = gen.sub_terrains["wide_up"].heights
        h = args.height_cm / 100
        difficulty = (heights.index(h) + 0.5) / len(heights)
        gen.num_rows = 1
        gen.difficulty_range = (difficulty, difficulty)
        cfg.scene.terrain.max_init_terrain_level = 0
        for name in ("wide_up", "narrow_up", "down"):
            gen.sub_terrains[name].heights = (h,)
        env = AS2WVecEnvWrapper(gym.make(task, cfg=cfg))
        sim = env.unwrapped
        validate_environment(env, snapshot)
        runner = OnPolicyRunner(env, agent.to_dict(), device=sim.device)
        runner.alg.actor_critic.load_state_dict(weights)
        policy = runner.get_inference_policy(device=sim.device)
        manager = sim.termination_manager
        lane = manager.get_term_cfg("lane_success").func
        obs, _ = env.get_observations()
        finished = torch.zeros(sim.num_envs, device=sim.device, dtype=torch.bool)
        peaks = torch.zeros_like(lane.peaks)
        outcomes = {key: torch.zeros_like(finished) for key in manager.active_terms}
        with torch.inference_mode():
            for _ in range(sim.max_episode_length):
                obs, _, dones, _ = env.step(policy(obs))
                ended = dones.bool() & ~finished
                peaks[ended] = lane.last_peaks[ended]
                for key, flags in outcomes.items():
                    flags[ended] = manager.get_term(key)[ended]
                finished |= ended
                if finished.all():
                    break
        if not finished.all():
            raise RuntimeError("Incomplete evaluation")
        report = {}
        for idx, name in enumerate(gen.sub_terrains):
            mask = lane.kind == idx
            values = peaks[mask]
            report[name] = {
                "attempts": int(mask.sum()),
                "outcomes": {key: int(flags[mask].sum()) for key, flags in outcomes.items()},
                "max_roll_deg": round(float(values[:, 0].max()), 2),
                "max_pitch_deg": round(float(values[:, 1].max()), 2),
                "max_rate_rad_s": round(float(values[:, 2].max()), 2),
            }
        print("STABLE_EVAL", json.dumps({"checkpoint": str(args.checkpoint), "height_cm": args.height_cm,
                                         "seed": args.seed, "terrain": report}))
    except Exception:
        # Kit fast shutdown may exit before the interpreter prints the exception.
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
