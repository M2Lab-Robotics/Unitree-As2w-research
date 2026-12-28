"""CTS v2 Stage 2 deployable full-terrain MDP terms."""
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass

from .all_terrain import BalancedVelocityCommand, BalancedVelocityCommandCfg, TrackingTerrainCurriculum
from .v2_rules import margin_cost


class GaitCommand(BalancedVelocityCommand):
    """Balanced omnidirectional commands with forward-biased uphill stair sampling."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        gen = env.scene.terrain.cfg.terrain_generator
        columns = env.scene.terrain.terrain_types
        self.uphill_stairs = torch.zeros_like(columns, dtype=torch.bool)
        total = sum(tile.proportion for tile in gen.sub_terrains.values())
        cumulative = 0.0
        for name, tile in gen.sub_terrains.items():
            start = round(gen.num_cols * cumulative / total)
            cumulative += tile.proportion
            if name in ("wide_stairs_inv", "narrow_stairs_inv"):
                end = round(gen.num_cols * cumulative / total)
                self.uphill_stairs |= (columns >= start) & (columns < end)
        self.complex_envs = ~self.flat_envs

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        super()._resample_command(env_ids)
        uphill_mask = self.uphill_stairs[env_ids] & ~self.standing_envs[env_ids]
        if uphill_mask.any():
            fwd_draw = torch.rand(len(env_ids), device=self.device) < self.cfg.uphill_forward_prob
            fwd_mask = uphill_mask & fwd_draw
            if fwd_mask.any():
                target_ids = env_ids[fwd_mask]
                mag = torch.empty(target_ids.numel(), device=self.device).uniform_(0.25, 1.0)
                self.vel_command_b[target_ids, 0] = mag * self.cfg.ranges.lin_vel_x[1]
                self.vel_command_b[target_ids, 1:] = 0.0
                self.command_mode[target_ids] = self.MODE_FORWARD


@configclass
class GaitCommandCfg(BalancedVelocityCommandCfg):
    class_type = GaitCommand
    standing_fraction: float = 0.10
    tracking_std: float = 0.28
    uphill_forward_prob: float = 0.80


def joint_margin_gait(env, legs, relax_complex: bool = True):
    """Keep soft 0.55 rad posture penalty on flat; keep only 0.12 rad hard limit on complex terrain."""
    data = env.scene["robot"].data
    flat = env.command_manager.get_term("base_velocity").flat_envs
    ids = legs.joint_ids
    return margin_cost(data.joint_pos[:, ids], data.default_joint_pos[:, ids],
                       data.soft_joint_pos_limits[:, ids], ~flat & relax_complex)


class FlatStopAnchor(ManagerTermBase):
    """Smooth-L1 planar drift penalty anchored after flat zero-command and post-push settle windows."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.zero_ticks = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.anchor_xy = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float32)
        self.anchored = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.last_push_seen = torch.full((env.num_envs,), -100000, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.zero_ticks[ids] = 0
        self.anchored[ids] = False
        self.last_push_seen[ids] = -100000

    def __call__(self, env, stop_settle_steps: int = 20, push_settle_steps: int = 100,
                 beta: float = 0.02, max_drift: float = 1.0):
        cmd = env.command_manager.get_term("base_velocity")
        active_zero = cmd.flat_envs & (cmd.vel_command_b == 0).all(dim=1)
        last_push = getattr(env, "_as2w_last_push_step", None)
        if last_push is not None:
            pushed = (last_push > self.last_push_seen) & (last_push >= 0)
            if pushed.any():
                self.anchored[pushed] = False
                self.last_push_seen[pushed] = last_push[pushed]
        self.zero_ticks = torch.where(active_zero, self.zero_ticks + 1, torch.zeros_like(self.zero_ticks))
        self.anchored &= active_zero
        since_push = int(env.common_step_counter) - self.last_push_seen
        ready = active_zero & (self.zero_ticks >= stop_settle_steps) & (since_push >= push_settle_steps)
        xy = env.scene["robot"].data.root_pos_w[:, :2]
        newly = ready & ~self.anchored
        if newly.any():
            self.anchor_xy[newly] = xy[newly]
            self.anchored |= newly
        drift = (xy - self.anchor_xy).norm(dim=1).clamp_max(max_drift)
        penalty = torch.where(drift < beta, 0.5 * drift.square() / beta, drift - 0.5 * beta)
        return penalty * self.anchored.float()


class GaitCurriculum(TrackingTerrainCurriculum):
    """Full-terrain curriculum with checkpoint signature and stricter stair travel threshold."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.randomize_initial_ep_len = True
        self.skip_next_update = False
        gen = env.scene.terrain.cfg.terrain_generator
        self.v2_signature = {
            "version": 1,
            "kind": "gait_v2",
            "size": tuple(gen.size),
            "columns": gen.num_cols,
            "rows": gen.num_rows,
            "seed": gen.seed,
            "tiles": tuple((k, float(t.proportion)) for k, t in gen.sub_terrains.items()),
        }

    def __call__(self, env, env_ids, advance: bool = True, promote_tracking: float = 0.68,
                 demote_tracking: float = 0.40, min_complex_distance: float = 1.8):
        if self.skip_next_update:
            self.skip_next_update = False
            return {}
        terrain = env.scene.terrain
        command = env.command_manager.get_term("base_velocity")
        if env.common_step_counter:
            if hasattr(command, "pop_mode_scores"):
                alpha = 0.1
                mode_sums, mode_counts = command.pop_mode_scores()
                for m in (
                    BalancedVelocityCommand.MODE_FORWARD,
                    BalancedVelocityCommand.MODE_REVERSE,
                    BalancedVelocityCommand.MODE_LATERAL,
                    BalancedVelocityCommand.MODE_TURNING,
                    BalancedVelocityCommand.MODE_COMBINED,
                    BalancedVelocityCommand.MODE_STOP,
                ):
                    if mode_counts[m] > 0:
                        val = mode_sums[m] / mode_counts[m]
                        if self.mode_seen[m]:
                            self.mode_tracking_ema[m] = (1 - alpha) * self.mode_tracking_ema[m] + alpha * val
                        else:
                            self.mode_tracking_ema[m] = val
                            self.mode_seen[m] = True
            ids = env_ids[env.reset_buf[env_ids].bool()]
            if ids.numel() > 0:
                duration = (env.episode_length_buf[ids] * env.step_dt).clamp_min(env.step_dt)
                scores = []
                for name in ("track_lin_vel_x_exp", "track_lin_vel_y_exp", "track_ang_vel_z_exp"):
                    weight = env.reward_manager.get_term_cfg(name).weight
                    scores.append(env.reward_manager._episode_sums[name][ids] / (duration * weight))
                tracking = torch.stack(scores, dim=1).amin(dim=1)
                failed = env.termination_manager.terminated[ids]
                active_terms = getattr(env.termination_manager, "active_terms", ())
                if "terrain_out_of_bounds" in active_terms:
                    oob = env.termination_manager.get_term("terrain_out_of_bounds")[ids].bool()
                else:
                    oob = torch.zeros_like(failed)
                distance = (env.scene["robot"].data.root_pos_w[ids, :2]
                            - env.scene.env_origins[ids, :2]).norm(dim=1)
                self.last_tracking[ids] = tracking
                self.has_episode[ids] = True
                complex_mask = ~command.flat_envs[ids]
                if complex_mask.any():
                    fail_rate = failed[complex_mask].float().mean()
                    if self.complex_seen:
                        self.complex_fail_ema = 0.9 * self.complex_fail_ema + 0.1 * fail_rate
                    else:
                        self.complex_fail_ema = fail_rate
                        self.complex_seen = True
                if advance:
                    survived = (env.episode_length_buf[ids] >= 0.8 * env.max_episode_length) | (oob & (duration >= 4.0))
                    moved = oob | (distance > min_complex_distance)
                    good = complex_mask & (tracking > promote_tracking) & survived & ~failed & moved
                    demote = complex_mask & (failed | (tracking < demote_tracking))
                    if hasattr(self, "progression"):
                        good, demote = self.progression(command, ids, good, failed,
                                                         tracking < demote_tracking, complex_mask)
                    streak = torch.where(good, self.streak[ids] + 1, 0)
                    promote = complex_mask & (streak >= 2)
                    self.streak[ids] = torch.where(promote, 0, streak)
                    terrain.update_env_origins(ids, promote, demote)

        zero = terrain.terrain_levels.new_tensor(0.0, dtype=torch.float32)
        levels = terrain.terrain_levels.float()
        complex_all = ~command.flat_envs
        metrics = {
            "complex_level": levels[complex_all].mean() if complex_all.any() else zero,
        }
        for i, name in enumerate(self.sub_terrain_names):
            if name == "flat":
                continue
            mask = self.terrain_kind == i
            metrics[f"level/{name}"] = levels[mask].mean() if mask.any() else zero
        for role_name, role_mask in (
            ("standing", command.standing_envs),
            ("flat_moving", command.flat_envs & ~command.standing_envs),
            ("complex", complex_all),
        ):
            seen = role_mask & self.has_episode
            metrics[f"tracking/{role_name}"] = self.last_tracking[seen].mean() if seen.any() else zero
        for mode_name, mode_idx in (
            ("forward", BalancedVelocityCommand.MODE_FORWARD),
            ("reverse", BalancedVelocityCommand.MODE_REVERSE),
            ("lateral", BalancedVelocityCommand.MODE_LATERAL),
            ("turning", BalancedVelocityCommand.MODE_TURNING),
            ("combined", BalancedVelocityCommand.MODE_COMBINED),
            ("stop", BalancedVelocityCommand.MODE_STOP),
        ):
            metrics[f"tracking/{mode_name}"] = self.mode_tracking_ema[mode_idx].clone()
        metrics["fail_rate/complex"] = self.complex_fail_ema.clone()
        return metrics
