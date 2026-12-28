# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Replay an AS2W checkpoint in Isaac Lab."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]
import cli_args


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="AS2W-CTS-V2-Step-Play-v0")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video_length", type=int, default=200)
    parser.add_argument("--steps", type=int, help="Stop after this many policy steps; default: until window closes")
    parser.add_argument("--disable_fabric", action="store_true")
    cli_args.add_rsl_rl_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.video_length < 1 or (args.steps is not None and args.steps < 1):
        parser.error("num_envs, video_length and steps must be positive")
    if args.video:
        args.enable_cameras = True
    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import torch
        from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
        import as2w_tasks  # noqa: F401; register AS2W tasks after launching Kit
        from as2w_tasks.validation import validate_environment
        from as2w_tasks.vec_env import AS2WVecEnvWrapper
        from deploy.common.config import load_config, config_digest
        from loco_rl.runners import OnPolicyRunner

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs,
                                use_fabric=not args.disable_fabric)
        agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
        log_root = ROOT / "logs/rsl_rl" / agent_cfg.experiment_name
        checkpoint = get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint)
        log_dir = Path(checkpoint).parent
        saved_config = load_config(log_dir / "params/deploy.yaml")
        if config_digest(saved_config) != config_digest(load_config()):
            raise ValueError("Checkpoint deployment snapshot differs from the current task configuration")

        env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
        if args.video:
            env = gym.wrappers.RecordVideo(
                env, video_folder=str(log_dir / "videos/play"),
                step_trigger=lambda step: step == 0, video_length=args.video_length,
                disable_logger=True,
            )
        env = AS2WVecEnvWrapper(env)
        validate_environment(env, saved_config)
        device = env.unwrapped.device
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
        runner.load(checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy(device=device)
        print(f"[AS2W] Replaying {checkpoint} on {device}")
        obs, _ = env.get_observations()
        limit = args.steps
        if args.video:
            limit = min(limit, args.video_length) if limit is not None else args.video_length
        step = 0
        with torch.inference_mode():
            while app.is_running() and (limit is None or step < limit):
                obs, _, _, _ = env.step(policy(obs))
                step += 1
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
