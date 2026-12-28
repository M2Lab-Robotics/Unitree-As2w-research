"""Evaluate fixed CTS v2 straight lanes. One complete episode per replica and reset seed."""

import argparse
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]
EVENTS = ("passed", "lateral", "back", "overshoot", "fell", "active_lift", "contacts", "landing", "height", "count")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, choices=(0, 1, 3), default=1, help="Use 0 for the empty lane control")
    parser.add_argument("--height", type=float, default=.12, help="Riser height in metres")
    parser.add_argument("--tread", type=float, default=.28, help="Tread depth in metres")
    parser.add_argument("--speed", type=float, default=.5, help="Approach speed in m/s")
    parser.add_argument("--num-envs", type=int, default=50)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026], help="Reset seeds on one fixed scene")
    parser.add_argument("--device", default="cuda:0")
    role = parser.add_mutually_exclusive_group()
    role.add_argument("--teacher", action="store_true", help="Evaluate only the privileged teacher")
    role.add_argument("--paired", action="store_true", help="Run both policies with matching reset seeds")
    args = parser.parse_args(argv)
    if args.count == 0:
        args.height = 0.
    elif not math.isfinite(args.height) or args.height <= 0:
        parser.error("Stair height must be finite and positive")
    if args.num_envs < 1 or not 0 < args.tread <= .6 or not 0 < args.speed <= 1.:
        parser.error("Expected positive environment count, tread in (0, 0.6] m and speed in (0, 1] m/s")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use distinct unsigned 32-bit seeds")
    return args


def rollout(env, policy, role, seed):
    """Capture terminal events from the lane's snapshot, never from the auto-reset state."""
    import numpy as np
    import torch

    sim = env.unwrapped
    lane = sim.termination_manager.get_term_cfg("lane_success").func
    data = sim.scene["robot"].data
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs, extras = env.reset()
    active = torch.ones(sim.num_envs, device=sim.device, dtype=torch.bool)
    teacher = torch.ones_like(active)
    events = {key: torch.zeros_like(lane.last[key]) for key in EVENTS}
    steps = torch.zeros_like(active, dtype=torch.long)
    first_crossing = torch.zeros_like(steps)
    valid = torch.zeros((sim.max_episode_length, sim.num_envs), device=sim.device, dtype=torch.bool)
    vx = torch.zeros_like(valid, dtype=torch.float)
    pitch = torch.zeros_like(vx)
    for tick in range(sim.max_episode_length):
        # fix_lane controls both the approach and the post-crossing stop. Both
        # observations have the same command at t, including the first brake tick.
        moving = sim.command_manager.get_command("base_velocity")[:, 0] > 0.
        inputs = (obs, extras["observations"]["critic"], teacher) if role == "teacher" else obs
        obs, _, dones, extras = env.step(policy(inputs))
        steps += active
        ended = dones.reshape(-1).bool() & active
        for key, target in events.items():
            target.copy_(torch.where(ended, lane.last[key], target))
        active &= ~ended
        crossed = active & lane.finished & (first_crossing == 0)
        first_crossing[crossed] = tick + 1
        valid[tick] = active & moving
        vx[tick] = data.root_lin_vel_b[:, 0]
        pitch[tick] = data.root_ang_vel_b[:, 1].abs()
        if not active.any():
            break
    if active.any():
        raise RuntimeError("Incomplete lane episodes at the configured timeout")
    n = valid.sum(0)
    vx.masked_fill_(~valid, 0.)
    mean = vx.sum(0) / n.clamp_min(1)
    variance = ((vx - mean).square() * valid).sum(0) / n.clamp_min(1)
    return {**{key: value.cpu() for key, value in events.items()},
            "crossing_s": (first_crossing * sim.step_dt).cpu(),
            "duration": (steps * sim.step_dt).cpu(), "vx_std": variance[n >= 2].sqrt().cpu(),
            "pitch": pitch[valid].cpu()}


def summarize(runs, count, height):
    """Pool trials across seeds. Smoothness excludes brake, hold and terminal reset samples."""
    import torch

    values = {key: torch.cat([row[key] for row in runs]) for key in runs[0]}
    if not (values["count"] == count).all() or not torch.isclose(values["height"].float(), torch.tensor(height)).all():
        raise ValueError("Observed lane geometry differs from the requested count or height")
    passed = values["passed"].bool()
    outside = values["lateral"].bool() | values["back"].bool() | values["overshoot"].bool()
    fell = values["fell"].bool()
    if (passed & (outside | fell)).any():
        raise ValueError("A lane cannot pass on a failed transition")
    total = passed.numel()
    durations = values["duration"][passed]
    crossings = values["crossing_s"][values["crossing_s"] > 0]
    velocity = values["vx_std"]
    pitch = values["pitch"]
    return {
        "attempts": total, "success": int(passed.sum()), "success_rate": float(passed.sum()) / total,
        "crossed": crossings.numel(), "mean_first_crossing_s": crossings.mean().item() if crossings.numel() else None,
        "success_by_env": passed.tolist(), "mean_success_s": durations.mean().item() if durations.numel() else None,
        "falls": int(fell.sum()), "out_of_bounds": int(outside.sum()),
        "timeout": int((~(passed | outside | fell)).sum()),
        **{"oob_" + key: int(values[key].sum()) for key in ("lateral", "back", "overshoot")},
        **{key: int(values[key].sum()) for key in ("contacts", "active_lift", "landing")},
        "contact_envs": int((values["contacts"] > 0).sum()),
        "active_lift_envs": int((values["active_lift"] > 0).sum()),
        "velocity_envs": velocity.numel(), "mean_vx_std_m_s": velocity.mean().item() if velocity.numel() else None,
        "pitch_samples": pitch.numel(), "p95_abs_pitch_rate_rad_s": torch.quantile(pitch, .95).item() if pitch.numel() else None,
    }


def main():
    args = parse_args()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device=args.device).app
    env = None
    try:
        import gymnasium as gym
        import torch
        from as2w_tasks.config.as2w.step_v2_cfg import StepPlayCfg
        from as2w_tasks.config.as2w.agents.rsl_rl_ppo_cfg import StepA0RunnerCfg
        from as2w_tasks.validation import validate_environment
        from as2w_tasks.vec_env import AS2WVecEnvWrapper
        from deploy.common.config import load_config
        from loco_rl.runners import OnPolicyRunner

        snapshot = load_config(args.checkpoint.parent / "params/deploy.yaml")
        if snapshot != load_config():
            raise ValueError("Checkpoint deployment parameters differ from this checkout")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        agent = StepA0RunnerCfg()
        if checkpoint.get("cts_norm") != agent.policy.latent_norm:
            raise ValueError("Expected a CTS checkpoint with matching latent normalization")
        cfg = StepPlayCfg()
        cfg.seed = 42
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.fix_lane(args.count, args.height, args.tread, args.speed)
        env = AS2WVecEnvWrapper(gym.make("AS2W-CTS-V2-Step-Play-v0", cfg=cfg))
        validate_environment(env, snapshot)
        runner = OnPolicyRunner(env, agent.to_dict(), device=env.unwrapped.device)
        runner.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"])
        policy = runner.get_inference_policy()
        roles = ("student", "teacher") if args.paired else ("teacher" if args.teacher else "student",)
        with torch.inference_mode():
            for role in roles:
                rows = [rollout(env, policy, role, seed) for seed in args.seeds]
                report = {
                    "checkpoint": str(args.checkpoint), "role": role, "scene_seed": cfg.seed,
                    "count": args.count, "height_m": args.height, "tread_m": args.tread, "speed_m_s": args.speed,
                    "by_seed": {str(seed): summarize([row], args.count, args.height)
                                for seed, row in zip(args.seeds, rows)},
                    "overall": summarize(rows, args.count, args.height),
                }
                print("STEP_V2_EVAL", json.dumps(report, allow_nan=False), flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
