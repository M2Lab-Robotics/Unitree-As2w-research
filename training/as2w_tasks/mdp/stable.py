"""Stability-first forward routes with a controlled start and stop."""
import math

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass

from .rough import LaneProgress


class RouteCommand(UniformVelocityCommand):
    """Sample a cruise speed, ramp up after settling, then latch the stop command."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cruise = torch.zeros_like(self.vel_command_b[:, 0])
        self.elapsed = torch.zeros_like(self.cruise)
        self.braking = torch.zeros_like(self.cruise, dtype=torch.bool)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.cruise[env_ids] = self.vel_command_b[env_ids, 0]
        self.vel_command_b[env_ids] = 0
        self.elapsed[env_ids] = 0
        self.braking[env_ids] = False

    def _update_command(self):
        self.elapsed += self._env.step_dt
        x = self.robot.data.root_pos_w[:, 0] - self._env.scene.env_origins[:, 0]
        self.braking |= x >= self.cfg.brake_at
        moving = (self.elapsed >= self.cfg.settle_s) & ~self.braking
        target = self.cruise * moving
        change = self.cfg.acceleration * self._env.step_dt
        self.vel_command_b[:, 0] += (target - self.vel_command_b[:, 0]).clamp(-change, change)


@configclass
class RouteCommandCfg(UniformVelocityCommandCfg):
    class_type = RouteCommand
    settle_s: float = 0.45
    acceleration: float = 0.8
    brake_at: float = 2.45


def body_angles(robot):
    gx, gy, gz = robot.projected_gravity_b.unbind(-1)
    return torch.atan2(gy.abs(), -gz), torch.asin(gx.abs().clamp_max(1))


class UnstableMotion(ManagerTermBase):
    """Terminate excessive tilt, persistent fast rotation, flight or leg dragging."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.counters = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.int32)

    def reset(self, env_ids=None):
        self.counters[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env, contacts: SceneEntityCfg, legs: SceneEntityCfg,
                 roll_deg: float, pitch_deg: float, rate: float, duration_s: float):
        robot = env.scene["robot"].data
        roll, pitch = body_angles(robot)
        forces = env.scene[contacts.name].data.net_forces_w
        moving = env.command_manager.get_term("base_velocity").elapsed > 0.25
        spinning = robot.root_ang_vel_b.norm(dim=1) > rate
        airborne = forces[:, contacts.body_ids, 2].amax(1) < 1.
        dragging = forces[:, legs.body_ids].norm(dim=2).amax(1) > 10.
        bad = torch.stack((spinning, airborne, dragging), dim=1) & moving[:, None]
        self.counters.copy_(torch.where(bad, self.counters + 1, 0))
        return ((roll > math.radians(roll_deg)) | (pitch > math.radians(pitch_deg))
                | (self.counters.amax(1) >= math.ceil(duration_s / env.step_dt)))


class StableRoute(LaneProgress):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.steps = torch.arange(1, 4, device=env.device)
        self.peaks = torch.zeros((env.num_envs, 3), device=env.device)
        self.last_peaks = torch.zeros_like(self.peaks)
        self.flat = self.kind == list(env.scene.terrain.cfg.terrain_generator.sub_terrains).index("flat")

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.last_peaks[ids] = self.peaks[ids]
        self.peaks[ids] = 0

    def _landing(self, over, loaded, step):
        # A touchdown on tread 3 cannot claim missed landings on treads 1 and 2.
        return over & loaded[:, :, None] & (step[:, :, None] == self.steps)

    def _finish(self, env, wx, loaded, support, safe, x, y):
        robot = env.scene["robot"].data
        command = env.command_manager.get_term("base_velocity")
        vx = command.command[:, 0]
        roll, pitch = body_angles(robot)
        rate = robot.root_ang_vel_b.norm(dim=1)
        values = torch.stack((roll.rad2deg(), pitch.rad2deg(), rate), dim=1)
        torch.maximum(self.peaks, values, out=self.peaks)
        speed = robot.root_lin_vel_b[:, :2].norm(dim=1)
        self.overspeed = (speed - vx - 0.10).clamp_min(0).square()
        self.drift = y.square() + robot.heading_w.square()
        self.tilt = roll.square() * 2 + pitch.square()
        self.tilt *= 1 + self.flat.float()
        self.unsupported = (2 - support.sum(1)).clamp_min(0).float() * (command.elapsed > 0.25)
        # Couple progress and stair bonuses to controlled motion, including on descent.
        quality = torch.exp(-6 * self.tilt - 0.2 * rate.square() - 4 * self.overspeed)
        self.progress *= quality * (vx > 0.05)
        self.clearance *= quality
        self.crossing *= quality
        self.landing *= quality

        stairs = self.direction != 0
        over_last = (wx > self.edges[:, -1:] + 0.12).all(1)
        supported = torch.where(stairs[:, None], loaded, support).sum(1) >= 3
        stopped = command.braking & (vx < 0.01) & (speed < 0.09) & (rate < 0.45)
        upright = (roll < math.radians(6)) & (pitch < math.radians(10))
        aligned = (y.abs() < 0.45) & (robot.heading_w.abs() < 0.30)
        settled = safe & stopped & upright & aligned & supported & (x > 2.3) & (x < 3.05)
        settled &= ~stairs | over_last
        self.stable.copy_(torch.where(settled, self.stable + 1, 0))
        self.passed.copy_(self.stable >= math.ceil(0.5 / env.step_dt))
        return self.passed


def joint_margin(env, legs: SceneEntityCfg):
    """Penalize approach to physical limits and extreme deviations from nominal."""
    robot = env.scene[legs.name].data
    q = robot.joint_pos[:, legs.joint_ids]
    lower, upper = robot.soft_joint_pos_limits[:, legs.joint_ids].unbind(-1)
    margin = torch.minimum(q - lower, upper - q)
    deviation = (q - robot.default_joint_pos[:, legs.joint_ids]).abs()
    return ((0.12 - margin).relu().square() + (deviation - 0.55).relu().square()).sum(1)


def excess_action(env):
    # Prevent an arbitrarily large raw output from hiding behind the low-pass clip.
    return (env.action_manager.action.abs() - 3.).relu().square().sum(1)


class StableCurriculum(ManagerTermBase):
    """Promote after consecutive controlled stops. Revisit easier levels at the cap."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.streak = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
        self.stats = torch.zeros((len(self.names), 5), device=env.device)

    def __call__(self, env, env_ids, advance: bool, passes: int):
        terrain = env.scene.terrain
        lane = env.termination_manager.get_term_cfg("lane_success").func
        if env.common_step_counter:
            ids = env_ids[env.reset_buf[env_ids].bool()]
            passed = lane.passed[ids]
            rows = torch.cat((torch.ones_like(lane.peaks[ids, :1]), passed[:, None].float(), lane.peaks[ids]), 1)
            self.stats.index_add_(0, lane.kind[ids], rows)
            if advance:
                streak = torch.where(passed, self.streak[ids] + 1, 0)
                promote = streak >= passes
                self.streak[ids] = torch.where(promote, 0, streak)
                terrain.update_env_origins(ids, promote, ~passed)
        result = {"level": terrain.terrain_levels.float().mean()}
        means = self.stats[:, 1:] / self.stats[:, :1].clamp_min(1)
        for i, name in enumerate(self.names):
            result[f"{name}/attempts"] = self.stats[i, 0].clone()
            for j, metric in enumerate(("pass_rate", "peak_roll_deg", "peak_pitch_deg", "peak_rate_rad_s")):
                result[f"{name}/{metric}"] = means[i, j]
        return result
