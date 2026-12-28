"""Direction-balanced commands and tracking-based terrain progression."""
import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass


class BalancedVelocityCommand(UniformVelocityCommand):
    """Include pure reverse, lateral, turning, stop and combined motion commands."""

    MODE_STANDING = 0
    MODE_FORWARD = 1
    MODE_REVERSE = 2
    MODE_LATERAL = 3
    MODE_TURNING = 4
    MODE_COMBINED = 5
    MODE_STOP = 6
    uphill = None

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        gen = env.scene.terrain.cfg.terrain_generator
        if "flat" not in gen.sub_terrains and cfg.standing_fraction == 0:
            # A dedicated evaluation scene can consist of one non-flat terrain.
            flat_fraction = 0.
        elif next(iter(gen.sub_terrains)) != "flat":
            raise ValueError("Fixed standing and flat-moving roles require the first terrain type to be flat")
        else:
            flat_fraction = gen.sub_terrains["flat"].proportion / sum(t.proportion for t in gen.sub_terrains.values())
        if cfg.standing_fraction and not 0 < cfg.standing_fraction < flat_fraction:
            raise ValueError("Standing fraction must be non-negative and smaller than the flat terrain fraction")
        columns = env.scene.terrain.terrain_types
        self.standing_envs = columns < round(gen.num_cols * cfg.standing_fraction)
        self.flat_envs = columns < round(gen.num_cols * flat_fraction)
        self.command_mode = torch.zeros_like(columns, dtype=torch.long)
        self.mode_score_sum = torch.zeros(7, device=columns.device, dtype=torch.float32)
        self.mode_step_count = torch.zeros(7, device=columns.device, dtype=torch.float32)
        print(f"[AS2W roles] standing={self.standing_envs.sum().item()}, "
              f"flat_moving={(self.flat_envs & ~self.standing_envs).sum().item()}, "
              f"complex={(~self.flat_envs).sum().item()} per rank")

    def _update_metrics(self):
        super()._update_metrics()
        std_sq = self.cfg.tracking_std ** 2
        lin_vel = self.robot.data.root_lin_vel_b
        ang_vel = self.robot.data.root_ang_vel_b
        ex = torch.exp(-(self.vel_command_b[:, 0] - lin_vel[:, 0]).square() / std_sq)
        ey = torch.exp(-(self.vel_command_b[:, 1] - lin_vel[:, 1]).square() / std_sq)
        ez = torch.exp(-(self.vel_command_b[:, 2] - ang_vel[:, 2]).square() / std_sq)
        upright = (-self.robot.data.projected_gravity_b[:, 2]).clamp_min(0.0)
        step_score = torch.minimum(torch.minimum(ex, ey), ez) * upright
        self.mode_score_sum.index_add_(0, self.command_mode, step_score)
        self.mode_step_count.index_add_(0, self.command_mode, torch.ones_like(step_score))

    def pop_mode_scores(self):
        sums = self.mode_score_sum.clone()
        counts = self.mode_step_count.clone()
        self.mode_score_sum.zero_()
        self.mode_step_count.zero_()
        return sums, counts

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        super()._resample_command(env_ids)
        cmd = self.vel_command_b[env_ids].clone()
        mode = torch.rand(len(env_ids), device=self.device)
        if self.uphill is not None:
            # Use the same random draws and speed range as ordinary forward commands.
            mode[self.uphill[env_ids]] = 0.
        forward = mode < 0.28
        reverse = (mode >= 0.28) & (mode < 0.56)
        lateral = (mode >= 0.56) & (mode < 0.70)
        turning = (mode >= 0.70) & (mode < 0.84)
        stop = mode >= 0.94
        # Keep pure single-axis magnitudes away from zero across all directions.
        magnitude = torch.empty(len(env_ids), device=self.device).uniform_(0.25, 1.0)
        sign = torch.where(torch.rand(len(env_ids), device=self.device) < 0.5, -1.0, 1.0)
        cmd[forward | reverse, 1:] = 0
        cmd[forward, 0] = magnitude[forward] * self.cfg.ranges.lin_vel_x[1]
        cmd[reverse, 0] = magnitude[reverse] * self.cfg.ranges.lin_vel_x[0]
        max_vy = max(abs(self.cfg.ranges.lin_vel_y[0]), abs(self.cfg.ranges.lin_vel_y[1]))
        max_wz = max(abs(self.cfg.ranges.ang_vel_z[0]), abs(self.cfg.ranges.ang_vel_z[1]))
        cmd[lateral, 0] = cmd[lateral, 2] = 0
        cmd[lateral, 1] = sign[lateral] * magnitude[lateral] * max_vy
        cmd[turning, :2] = 0
        cmd[turning, 2] = sign[turning] * magnitude[turning] * max_wz
        cmd[stop] = 0
        modes = torch.full((len(env_ids),), self.MODE_COMBINED, device=self.device, dtype=torch.long)
        modes[forward] = self.MODE_FORWARD
        modes[reverse] = self.MODE_REVERSE
        modes[lateral] = self.MODE_LATERAL
        modes[turning] = self.MODE_TURNING
        modes[stop] = self.MODE_STOP
        # Role assignment survives resets and resampling; standing is always on flat ground.
        standing_mask = self.standing_envs[env_ids]
        self.is_standing_env[env_ids] = standing_mask
        cmd[standing_mask] = 0
        modes[standing_mask] = self.MODE_STANDING
        self.vel_command_b[env_ids] = cmd
        self.command_mode[env_ids] = modes


class StairForwardCommand(BalancedVelocityCommand):
    """Keep sampling speed, but maintain forward travel throughout each uphill trial."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        gen = env.scene.terrain.cfg.terrain_generator
        columns = env.scene.terrain.terrain_types
        self.uphill = torch.zeros_like(columns, dtype=torch.bool)
        total = sum(tile.proportion for tile in gen.sub_terrains.values())
        cumulative = 0.
        for name, tile in gen.sub_terrains.items():
            start = round(gen.num_cols * cumulative / total)
            cumulative += tile.proportion
            if name in ("wide_stairs_inv", "narrow_stairs_inv"):
                end = round(gen.num_cols * cumulative / total)
                self.uphill |= (columns >= start) & (columns < end)


@configclass
class BalancedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type = BalancedVelocityCommand
    standing_fraction: float = 0.15
    tracking_std: float = 0.28


def role_posture_l2(env, legs):
    """Stronger nominal leg pose on flat terrain, especially the fixed standing group."""
    command = env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"].data
    error = (robot.joint_pos[:, legs.joint_ids] - robot.default_joint_pos[:, legs.joint_ids]).square().sum(1)
    weight = torch.where(command.standing_envs, 1., 0.35) * command.flat_envs
    return error * weight


def flat_upright_l2(env):
    command = env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"].data
    return robot.projected_gravity_b[:, :2].square().sum(1) * command.flat_envs


def standing_motion_l2(env, wheels, include_flat_stops: bool = False):
    """Penalize standing motion, optionally including exact zero commands on flat ground."""
    command = env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"].data
    motion = (robot.root_lin_vel_b.square().sum(1) + 0.25 * robot.root_ang_vel_b.square().sum(1)
              + 0.01 * robot.joint_vel[:, wheels.joint_ids].square().sum(1))
    if include_flat_stops:
        # Read the command for this step, including the first step after a reset.
        return motion * (command.flat_envs & (command.vel_command_b == 0).all(dim=1))
    return motion * command.standing_envs


def tile_out_of_bounds(env, margin: float = 0.5):
    """Reset symmetrically before leaving the assigned terrain tile."""
    position = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    half_size = position.new_tensor(env.scene.terrain.cfg.terrain_generator.size) / 2
    return (position.abs() > half_size - margin).any(dim=1)


class TrackingTerrainCurriculum(ManagerTermBase):
    """Promote sustained accurate complex-terrain locomotion and report per-group metrics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        terrain = env.scene.terrain
        gen = terrain.cfg.terrain_generator
        self.sub_terrain_names = list(gen.sub_terrains.keys())
        types = list(gen.sub_terrains.values())
        weights = torch.tensor([t.proportion for t in types], device=env.device, dtype=torch.float32)
        column = terrain.terrain_types.float() / gen.num_cols + 1e-4
        self.terrain_kind = torch.bucketize(
            column, weights.cumsum(0) / weights.sum(), right=True
        ).clamp_max(len(types) - 1)
        self.last_tracking = torch.zeros(env.num_envs, device=env.device)
        self.has_episode = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.mode_tracking_ema = torch.zeros(7, device=env.device)
        self.mode_seen = torch.zeros(7, device=env.device, dtype=torch.bool)
        self.complex_fail_ema = torch.zeros((), device=env.device)
        self.complex_seen = False

    def __call__(self, env, env_ids, advance: bool = True):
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
                    moved = oob | (distance > 0.5)
                    good = complex_mask & (tracking > 0.75) & survived & ~failed & moved
                    streak = torch.where(good, self.streak[ids] + 1, 0)
                    promote = complex_mask & (streak >= 2)
                    demote = complex_mask & (failed | (tracking < 0.45))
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
