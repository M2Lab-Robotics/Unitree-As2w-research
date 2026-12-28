"""V4.0a perceptive CTS MDP terms with fixed bidirectional uphill windows."""

import math

import torch
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_from_euler_xyz

from . import gait_v3_1
from .gait_v2 import GaitCommand
from .gait_v3_rules import lateral_cost
from .gait_v4_rules import BidirStairWindow, costs_v4, height_valid_from_rays
from .rewards import custom_track_ang_vel_z_exp
from .v2_events import wheel_centres


def scan_observation(env, height_offset: float = 0.4, clip_limit: float = 1.0) -> torch.Tensor:
    """Return single-frame [N, 374] = (height[187], valid[187]) from raw scanner rays."""
    robot = env.scene["robot"].data
    rays_z = env.scene["height_scanner"].data.ray_hits_w[..., 2]
    return height_valid_from_rays(robot.root_pos_w[:, 2:3], rays_z, height_offset, clip_limit)


class Command(gait_v3_1.Command):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.window = BidirStairWindow(env.scene.terrain)
        # [fwd_completed, fwd_pass, fwd_hit, fwd_exit, rev_completed, rev_pass, rev_hit, rev_exit]
        self.v4_window_stats = torch.zeros(8, device=env.device, dtype=torch.float64)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if ids.numel() == 0:
            return
        # Call BalancedVelocityCommand -> GaitCommand base logic, then override uphill bias symmetrically.
        prev = self.command_mode[ids]
        moving = self.vel_command_b[ids].any(1) & (self.command_counter[ids] > 0)
        super(GaitCommand, self)._resample_command(ids)
        uphill_mask = self.uphill_stairs[ids] & ~self.standing_envs[ids]
        if uphill_mask.any():
            draw = torch.rand(len(ids), device=self.device)
            fwd_mask = uphill_mask & (draw < 0.40)
            rev_mask = uphill_mask & (draw >= 0.40) & (draw < 0.80)
            if fwd_mask.any():
                target = ids[fwd_mask]
                mag = torch.empty(target.numel(), device=self.device).uniform_(0.25, 1.0)
                self.vel_command_b[target, 0] = mag * self.cfg.ranges.lin_vel_x[1]
                self.vel_command_b[target, 1:] = 0.0
                self.command_mode[target] = self.MODE_FORWARD
            if rev_mask.any():
                target = ids[rev_mask]
                mag = torch.empty(target.numel(), device=self.device).uniform_(0.25, 1.0)
                self.vel_command_b[target, 0] = -mag * abs(self.cfg.ranges.lin_vel_x[0])
                self.vel_command_b[target, 1:] = 0.0
                self.command_mode[target] = self.MODE_REVERSE

        eligible = self.flat_envs[ids] & moving
        stop = eligible & (
            (self.command_mode[ids] == self.MODE_STOP)
            | (torch.rand(len(ids), device=self.device) < 0.19 / 0.94)
        )
        self.vel_command_b[ids[stop]] = 0
        self.command_mode[ids[stop]] = self.MODE_STOP
        self.transitions.index_add_(0, prev, stop.float())

        locked = ids[self.window.active[ids]]
        if locked.numel():
            s = self.window.dir_sign[locked]
            u = self.speed[locked]
            self.vel_command_b[locked] = 0
            self.vel_command_b[locked, 0] = s * u
            self.command_mode[locked] = torch.where(s > 0, self.MODE_FORWARD, self.MODE_REVERSE)
            self.time_left[locked] = 6.01


def reset_window(env, env_ids, probability: float = 0.5, reverse_prob: float = 0.3):
    cmd = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    ids = env_ids
    special = cmd.uphill_stairs[ids] & (torch.rand(len(ids), device=env.device) < probability)
    direction = torch.randint(4, (len(ids),), device=env.device) * (math.pi / 2)
    axis = torch.stack((direction.cos(), direction.sin()), 1).round()
    is_rev = torch.rand(len(ids), device=env.device) < reverse_prob
    dir_sign = torch.where(is_rev, -torch.ones(len(ids), device=env.device), torch.ones(len(ids), device=env.device))
    ascent_sign = torch.ones(len(ids), device=env.device)
    cmd.window.reset(ids, special, axis, terrain.env_origins[ids, 2], dir_sign=dir_sign, ascent_sign=ascent_sign)
    cmd.zero_ticks[ids] = 0
    cmd.ready[ids] = False
    if hasattr(env, "_as2w_last_push_step"):
        env._as2w_last_push_step[ids] = -100000
    sub = ids[special]
    if sub.numel():
        robot = env.scene["robot"]
        pose = robot.data.root_state_w[sub, :7].clone()
        pose[:, :2] = terrain.env_origins[sub, :2] + torch.empty_like(pose[:, :2]).uniform_(-0.03, 0.03)
        roll, pitch, _ = euler_xyz_from_quat(pose[:, 3:7])
        yaw_offset = torch.where(is_rev[special], math.pi, 0.0)
        yaw = direction[special] + yaw_offset + torch.empty_like(roll).uniform_(-math.pi / 36, math.pi / 36)
        pose[:, 3:] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim(pose, env_ids=sub)
        cmd.speed[sub] = torch.empty_like(yaw).uniform_(0.35, 0.75)


class Curriculum(gait_v3_1.Curriculum):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.v2_signature.update(kind="gait_v4", version=1)
        # [up_fwd, up_rev, down_fwd, down_rev] x [attempts, passed, out, up, down]
        self.dir_counts = torch.zeros((4, 5), device=env.device)

    def progression(self, cmd, ids, good, failed, low_score, complex_mask):
        w = cmd.window
        group = w.special[ids]
        passed = (w.passed[ids] == 2) & ~w.out[ids] & ~failed
        is_up = w.ascent_sign[ids] > 0
        is_fwd = w.dir_sign[ids] > 0
        bucket = torch.where(is_up, 0, 2) + torch.where(is_fwd, 0, 1)
        good_out, down_out = super().progression(cmd, ids, good, failed, low_score, complex_mask)
        up = good_out & (self.streak[ids] >= 1)
        vals = torch.stack((group, passed & group, w.out[ids] & group, up & group, down_out & group), 1).float()
        self.dir_counts.index_add_(0, bucket.long(), vals)
        return good_out, down_out


def components(env, wheels, contacts, legs, key):
    c = env.command_manager.get_term("base_velocity")
    if c.last_step == env.common_step_counter:
        return c.values[key]
    c.last_step = env.common_step_counter
    data = env.scene["robot"].data
    pos = data.root_pos_w[:, :2]
    zero = c.flat_envs & ~c.vel_command_b.any(1)
    c.zero_ticks = torch.where(zero, c.zero_ticks + 1, 0)
    last = getattr(env, "_as2w_last_push_step", None)
    ready = c.zero_ticks >= 20
    if last is not None:
        ready &= env.common_step_counter - last >= 100
    c.anchor = torch.where((ready & ~c.ready)[:, None], pos, c.anchor)
    c.ready = ready
    drift = (pos - c.anchor).norm(dim=1).clamp_max(1.0)
    anchor = torch.where(drift < 0.02, 25 * drift.square(), drift - 0.01)
    pose = (data.joint_pos[:, legs.joint_ids] - data.default_joint_pos[:, legs.joint_ids]).square().sum(1)
    b = wheels.body_ids
    quat = data.body_quat_w[:, b]
    centres = wheel_centres(data.body_link_pos_w[:, b], quat)
    axis = torch.zeros_like(centres)
    axis[..., 1] = 1
    force = env.scene[contacts.name].data.net_forces_w[:, contacts.body_ids]
    slip = lateral_cost(
        centres,
        quat_apply(quat, axis),
        data.body_com_pos_w[:, b],
        data.body_com_lin_vel_w[:, b],
        data.body_ang_vel_w[:, b],
        force[..., 2],
    )
    target = env.action_manager.get_term("wheel_joint_vel").processed_actions
    w = c.window
    origin = env.scene.terrain.env_origins
    was_active = w.active.clone()
    event, stall_v3, spin = w.update(
        centres - origin[:, None],
        force,
        data.root_pos_w - origin,
        data.root_lin_vel_w,
        data.joint_vel[:, wheels.joint_ids],
        env.termination_manager.terminated,
    )
    c.time_left.masked_fill_(was_active & ~w.active, 0.0)
    forward = quat_apply(data.root_quat_w, data.FORWARD_VEC_B)[:, :2]
    fell = env.termination_manager.terminated
    align, stall, pitch, leg, energy, after_hit = costs_v4(
        w,
        was_active,
        fell,
        data.root_pos_w[:, :2] - origin[:, :2],
        forward,
        data.root_lin_vel_w[:, :2],
        c.speed,
        data.root_ang_vel_b[:, 1],
        data.joint_vel[:, legs.joint_ids],
        c.ready,
    )
    std = torch.where(was_active, 0.20, 0.28)
    c.values = {
        "flat_stop_anchor": anchor * ready,
        "stop_pose": 0.65 * pose * ready * ~c.standing_envs * c.ramp,
        "stop_target": (target.abs() / 0.5).clamp_max(2).mean(1) * ready * c.ramp,
        "stop_slip": slip * ready * c.ramp * (1.0 + c.increment),
        "step_pass": event * c.ramp / env.step_dt,
        "step_stall": stall,
        "step_spin": spin * c.ramp,
        "track_ang_vel_z_exp": custom_track_ang_vel_z_exp(env, std, "base_velocity"),
        "step_align": align * c.increment,
        "step_pitch": pitch * c.increment,
        "stop_leg_vel": leg * c.increment,
    }
    ended = was_active & (~w.active | env.reset_buf.bool())
    c.align_integral = torch.where(was_active & (w.ticks == 1), 0.0, c.align_integral)
    c.align_integral += 0.10 * align * c.increment * env.step_dt
    c.window_stats[:11] += torch.stack(
        (
            ended,
            ended & (w.first > 0),
            ended & w.out,
            c.align_integral * ended,
            was_active,
            was_active & (w.blocked >= 3).any(1),
            after_hit,
            stall > 0,
            c.ready,
            c.ready & (energy >= 4),
            energy * c.ready,
        )
    ).sum(1)
    fwd_end = ended & (w.dir_sign > 0)
    rev_end = ended & (w.dir_sign < 0)
    passed_end = (w.passed == 2) & ~w.out & ~fell
    c.v4_window_stats += torch.stack(
        (
            fwd_end,
            fwd_end & passed_end,
            fwd_end & (w.first > 0),
            fwd_end & w.out,
            rev_end,
            rev_end & passed_end,
            rev_end & (w.first > 0),
            rev_end & w.out,
        )
    ).sum(1)
    return c.values[key]
