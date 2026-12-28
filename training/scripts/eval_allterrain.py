"""Deterministic fixed-terrain, fixed-command benchmark for HIM and CTS checkpoints."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT)]

COMMAND_PRESETS = {
    "standing": (0.0, 0.0, 0.0),
    "forward": (0.5, 0.0, 0.0),
    "reverse": (-0.5, 0.0, 0.0),
    "lateral": (0.0, 0.25, 0.0),
    "turning": (0.0, 0.0, 0.6),
}


def summarize_mode_metrics(
    terrain_names,
    terrain_kind,
    vel_err_xy,
    vel_err_yaw,
    tracking_score,
    max_tilt_deg,
    action_rate_sum,
    step_counts,
    fell,
    oob,
):
    """Aggregate per-environment first-episode evaluation metrics by overall and sub-terrain."""
    kind = np.asarray(terrain_kind, dtype=np.int64)
    err_xy = np.asarray(vel_err_xy, dtype=np.float64)
    err_yaw = np.asarray(vel_err_yaw, dtype=np.float64)
    track = np.asarray(tracking_score, dtype=np.float64)
    tilt = np.asarray(max_tilt_deg, dtype=np.float64)
    act_rate = np.asarray(action_rate_sum, dtype=np.float64)
    steps = np.asarray(step_counts, dtype=np.float64)
    fell_arr = np.asarray(fell, dtype=np.float64)
    oob_arr = np.asarray(oob, dtype=np.float64)

    def _agg(mask):
        denom = np.maximum(steps[mask], 1.0)
        return {
            "envs": int(mask.sum()),
            "mean_vel_err_xy": round(float((err_xy[mask] / denom).mean()), 4),
            "mean_vel_err_yaw": round(float((err_yaw[mask] / denom).mean()), 4),
            "mean_tracking": round(float((track[mask] / denom).mean()), 4),
            "max_tilt_deg": round(float(tilt[mask].max()), 2),
            "mean_action_rate": round(float((act_rate[mask] / denom).mean()), 4),
            "fall_rate": round(float(fell_arr[mask].mean()), 4),
            "oob_rate": round(float(oob_arr[mask].mean()), 4),
            "mean_steps": round(float(steps[mask].mean()), 1),
        }

    all_mask = np.ones(len(kind), dtype=bool)
    by_terrain = {}
    for idx, name in enumerate(terrain_names):
        mask = kind == idx
        if mask.any():
            by_terrain[name] = _agg(mask)
    return {"overall": _agg(all_mask) if all_mask.any() else {}, "terrain": by_terrain}


def parse_args(argv=None, benchmark=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--level", type=int, choices=range(8), default=2,
                        help="Fixed terrain difficulty row (0..7)")
    parser.add_argument("--num-envs", type=int, default=40,
                        help="Parallel trials (mixed terrain requires a multiple of 20)")
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--modes", default="standing,forward,reverse,lateral,turning",
                        help="Comma-separated presets: standing, forward, reverse, lateral, turning"
                             + (", stop (flat only)" if benchmark else ""))
    if benchmark:
        policy = parser.add_mutually_exclusive_group()
        policy.add_argument("--teacher", action="store_true", help="Evaluate only the privileged CTS teacher")
        policy.add_argument("--paired", action="store_true", help="Run student and teacher with paired resets")
        parser.add_argument("--seeds", nargs="+", type=int, help="Reset seeds on the same scene (built with --seed)")
        parser.add_argument("--step-height", type=float, help="Override stair height in metres")
        parser.add_argument("--step-width", type=float, help="Override stair tread depth in metres")
        parser.add_argument("--stop-at", type=float, default=3., help="Seconds of forward motion before stop mode brakes")
        parser.add_argument("--push-at", type=float, help="Apply a 0.3 m/s lateral impulse while stationary")
        parser.add_argument("--terrain", required=True, choices=(
            "flat", "rough", "slope", "slope_inv", "blocks", "wide_stairs", "wide_stairs_inv",
            "narrow_stairs", "narrow_stairs_inv"))
        parser.set_defaults(num_envs=50, modes="forward", duration_s=15.)
    args = parser.parse_args(argv)
    if benchmark and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if benchmark and "stairs" in args.terrain and args.modes != "forward":
        parser.error("Stair trials require the forward preset")
    if not benchmark and (args.num_envs < 20 or args.num_envs % 20 != 0):
        parser.error("--num-envs must be a positive multiple of 20")
    if not math.isfinite(args.duration_s) or args.duration_s <= 0:
        parser.error("--duration-s must be positive")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if benchmark:
        for size in (args.step_width, args.step_height):
            if size is not None and ("stairs" not in args.terrain or not 0 < size <= 1.):
                parser.error("Stair dimensions must be in (0, 1] m and require a stair terrain")
        if "stop" in modes and (args.terrain != "flat" or not 0 < args.stop_at < args.duration_s):
            parser.error("stop requires flat terrain and 0 < --stop-at < --duration-s")
        if args.push_at is not None:
            earliest = args.stop_at if "stop" in modes else 0.
            if (args.terrain != "flat" or not set(modes) <= {"standing", "stop"}
                    or not earliest <= args.push_at < args.duration_s - 2.):
                parser.error("--push-at needs a flat standing/stop trial with over 2 s left after the push")
    unknown = [m for m in modes if m not in COMMAND_PRESETS and not (benchmark and m == "stop")]
    if not modes or unknown:
        parser.error(f"Unknown modes: {unknown}. Choices: {', '.join(COMMAND_PRESETS)}")
    if len(set(modes)) != len(modes):
        parser.error("Specify each mode once")
    args.mode_list = modes
    return args


def main(benchmark=False):
    args = parse_args(benchmark=benchmark)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device=args.device).app
    env = None
    try:
        import gymnasium as gym
        import torch
        from as2w_tasks.config.as2w.all_terrain_cfg import AllTerrainPlayEnvCfg
        from as2w_tasks.config.as2w.agents.rsl_rl_ppo_cfg import AllTerrainRunnerCfg, AllTerrainCTSRunnerCfg
        from as2w_tasks.validation import validate_environment
        from as2w_tasks.vec_env import AS2WVecEnvWrapper
        from deploy.common.config import load_config
        from loco_rl.runners import OnPolicyRunner

        snapshot = load_config(args.checkpoint.parent / "params/deploy.yaml")
        if snapshot != load_config():
            raise ValueError("Checkpoint deployment parameters differ from this checkout")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        weights = checkpoint["model_state_dict"]

        cfg = AllTerrainPlayEnvCfg()
        cts = "student_encoder.0.weight" in weights
        if benchmark and (args.teacher or args.paired) and not cts:
            raise ValueError("Teacher diagnostics require a CTS checkpoint")
        agent = AllTerrainCTSRunnerCfg() if cts else AllTerrainRunnerCfg()
        if cts:
            agent.policy.latent_norm = checkpoint["cts_norm"]
            if weights["teacher_encoder.0.weight"].shape[1] == 255:
                agent.policy.teacher_obs_mode = "full"
        task = "AS2W-AllTerrain-CTS-Play-v0" if cts else "AS2W-AllTerrain-HIM-Play-v0"
        cfg.seed = args.seed
        cfg.sim.device = args.device
        cfg.scene.num_envs = args.num_envs
        cfg.episode_length_s = max(cfg.episode_length_s, args.duration_s + 1.0)
        gen = cfg.scene.terrain.terrain_generator
        difficulty = (args.level + 0.5) / 8.0
        gen.num_rows = 1
        gen.num_cols = 20
        gen.difficulty_range = (difficulty, difficulty)
        cfg.scene.terrain.max_init_terrain_level = 0
        cfg.commands.base_velocity.standing_fraction = 0.0
        cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
        cfg.events.push_robot = None
        cfg.events.sustained_push_robot = None
        cfg.observations.policy.enable_corruption = False
        cfg.curriculum.terrain_levels.params["advance"] = False

        if benchmark:
            from training.scripts.eval_benchmark import Trial, Diagnostics, configure
            configure(cfg, args)
        env = AS2WVecEnvWrapper(gym.make(task, cfg=cfg))
        sim = env.unwrapped
        validate_environment(env, snapshot)
        runner = OnPolicyRunner(env, agent.to_dict(), device=sim.device)
        runner.alg.actor_critic.load_state_dict(weights)
        policy = runner.get_inference_policy(device=sim.device)

        terrain_names = list(gen.sub_terrains.keys())
        types = list(gen.sub_terrains.values())
        prop = torch.tensor([t.proportion for t in types], device=sim.device, dtype=torch.float32)
        col = sim.scene.terrain.terrain_types.float() / gen.num_cols + 1e-4
        terrain_kind = torch.bucketize(col, prop.cumsum(0) / prop.sum(), right=True).clamp_max(len(types) - 1)
        command_term = sim.command_manager.get_term("base_velocity")
        robot_data = sim.scene["robot"].data
        term_mgr = sim.termination_manager
        has_oob = "terrain_out_of_bounds" in term_mgr.active_terms
        steps = math.ceil(args.duration_s / sim.step_dt)
        std_sq = 0.28 ** 2

        seeds = (args.seeds if benchmark else None) or [args.seed]
        roles = ["student" if cts else "him"]
        if benchmark and (args.teacher or args.paired):
            roles = ["student", "teacher"] if args.paired else ["teacher"]
        teacher_mask = torch.ones(sim.num_envs, dtype=torch.bool, device=sim.device)
        with torch.inference_mode():
            for seed, role, mode in itertools.product(seeds, roles, args.mode_list):
                if mode == args.mode_list[0]:
                    results = {}
                torch.manual_seed(seed)
                obs, extras = env.reset()
                preset = "forward" if mode == "stop" else mode
                target = torch.tensor(COMMAND_PRESETS[preset], device=sim.device, dtype=torch.float32)
                active = torch.ones(sim.num_envs, device=sim.device, dtype=torch.bool)
                err_xy = torch.zeros(sim.num_envs, device=sim.device)
                err_yaw = torch.zeros(sim.num_envs, device=sim.device)
                track = torch.zeros(sim.num_envs, device=sim.device)
                max_tilt = torch.zeros(sim.num_envs, device=sim.device)
                act_rate = torch.zeros(sim.num_envs, device=sim.device)
                step_counts = torch.zeros(sim.num_envs, device=sim.device)
                fell = torch.zeros(sim.num_envs, device=sim.device, dtype=torch.bool)
                oob = torch.zeros(sim.num_envs, device=sim.device, dtype=torch.bool)
                prev_action = None

                commands = target.expand(sim.num_envs, 3).clone()
                if benchmark:
                    trial = Trial(sim, args)
                    diagnostics = Diagnostics(sim, args, mode, trial)
                    scale = target.new_tensor(snapshot["commands_scale"])
                    command_history = (commands * scale).unsqueeze(1).repeat(1, 6, 1)
                for tick in range(steps):
                    if benchmark:
                        if mode == "stop" and tick >= diagnostics.stop_tick:
                            commands.zero_()
                        if tick == diagnostics.push_tick:
                            diagnostics.push(active)
                        if trial.stairs:
                            commands[trial.hold > 0] = 0.
                        command_history = command_history.roll(1, dims=1)
                        command_history[:, 0] = commands * scale
                        obs.view(sim.num_envs, 6, 57)[:, :, 6:9] = command_history
                    command_term.vel_command_b[:] = commands
                    command_term.is_standing_env[:] = commands.eq(0).all(dim=1)
                    if role == "teacher":
                        # Both inputs are from reset or the previous step, before advancing physics.
                        critic = extras["observations"]["critic"].clone()
                        critic[:, 6:9] = command_history[:, 0]
                        actions = policy((obs, critic, teacher_mask))
                    else:
                        actions = policy(obs)
                    obs, _, dones, extras = env.step(actions)
                    if benchmark:
                        # env.step auto-resets done environments. Never score reset states.
                        ended = dones.bool() & active
                        if has_oob:
                            oob |= ended & term_mgr.get_term("terrain_out_of_bounds").bool()
                        fell |= ended & term_mgr.terminated.bool() & ~oob
                        active &= ~ended
                    if active.any():
                        lin_err = commands[:, :2] - robot_data.root_lin_vel_b[:, :2]
                        yaw_err = (commands[:, 2] - robot_data.root_ang_vel_b[:, 2]).abs()
                        ex = torch.exp(-(lin_err[:, 0]).square() / std_sq)
                        ey = torch.exp(-(lin_err[:, 1]).square() / std_sq)
                        ez = torch.exp(-yaw_err.square() / std_sq)
                        upright = (-robot_data.projected_gravity_b[:, 2]).clamp_min(0.0)
                        score = torch.minimum(torch.minimum(ex, ey), ez) * upright
                        tilt = torch.rad2deg(torch.acos((-robot_data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
                        delta_a = (actions - prev_action).norm(dim=-1) if prev_action is not None else torch.zeros_like(yaw_err)

                        err_xy[active] += lin_err.norm(dim=-1)[active]
                        err_yaw[active] += yaw_err[active]
                        track[active] += score[active]
                        max_tilt[active] = torch.maximum(max_tilt[active], tilt[active])
                        act_rate[active] += delta_a[active]
                        step_counts[active] += 1.0

                        ended = dones.bool() & active
                        if not benchmark and ended.any():
                            fell[ended] = term_mgr.terminated[ended].bool()
                            if has_oob:
                                oob[ended] = term_mgr.get_term("terrain_out_of_bounds")[ended].bool()
                            active[ended] = False
                    if benchmark:
                        diagnostics.record(active, tick, commands)
                        trial.update(active, oob, tick + 1)
                    prev_action = actions
                    if not active.any():
                        break

                results[mode] = summarize_mode_metrics(
                    terrain_names, terrain_kind.cpu().numpy(),
                    err_xy.cpu().numpy(), err_yaw.cpu().numpy(), track.cpu().numpy(),
                    max_tilt.cpu().numpy(), act_rate.cpu().numpy(), step_counts.cpu().numpy(),
                    fell.cpu().numpy(), oob.cpu().numpy(),
                )

                if benchmark:
                    results[mode]["trial"] = trial.report(fell, oob)
                    results[mode]["diagnostics"] = diagnostics.report()

                if mode == args.mode_list[-1]:
                    print("ALLTERRAIN_EVAL", json.dumps({
                        "checkpoint": str(args.checkpoint),
                        "level": args.level, "terrain": getattr(args, "terrain", "mixed"),
                        "num_envs": args.num_envs, "role": role,
                        "duration_s": args.duration_s,
                        "seed": seed, "scene_seed": args.seed,
                        "modes": results,
                    }), flush=True)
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
