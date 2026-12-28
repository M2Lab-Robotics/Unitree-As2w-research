"""V3.1 extends the cached V3 costs without advancing the staircase twice."""

import torch
from isaaclab.utils.math import quat_apply

from . import gait_v3
from .gait_v3_1_rules import costs
from .rewards import custom_track_ang_vel_z_exp


class Command(gait_v3.Command):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.increment = 1.0
        self.window_stats = torch.zeros(15, device=env.device, dtype=torch.float64)
        self.align_integral = torch.zeros_like(self.speed)


class Curriculum(gait_v3.Curriculum):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.v2_signature.update(kind="gait_v3_1", version=1)
        self.scene = env.scene
        self.events = env.event_manager

    def progression(self, cmd, ids, good, failed, low_score, complex_mask):
        mat = self.events.get_term_cfg("randomize_foot_physics_material").func
        high = cmd.window.special[ids] & (self.scene.terrain.terrain_levels[ids] >= 7)
        wet = high & (mat.mu[ids] <= 0.45)
        passed = (cmd.window.passed[ids] == 2) & ~cmd.window.out[ids] & ~failed
        cmd.window_stats[11:] += torch.stack((high, wet, wet & passed, wet & failed)).sum(1)
        return super().progression(cmd, ids, good, failed, low_score, complex_mask)


def components(env, wheels, contacts, legs, key):
    c = env.command_manager.get_term("base_velocity")
    if c.last_step == env.common_step_counter:
        return c.values[key]
    w = c.window
    active = w.active.clone()
    gait_v3.components(env, wheels, contacts, legs, "step_pass")
    data = env.scene["robot"].data
    forward = quat_apply(data.root_quat_w, data.FORWARD_VEC_B)[:, :2]
    fell = env.termination_manager.terminated
    align, stall, pitch, leg, energy, after_hit = costs(
        w,
        active,
        fell,
        data.root_pos_w[:, :2] - env.scene.terrain.env_origins[:, :2],
        forward,
        data.root_lin_vel_w[:, :2],
        c.speed,
        data.root_ang_vel_b[:, 1],
        data.joint_vel[:, legs.joint_ids],
        c.ready,
    )
    std = torch.where(active, 0.20, 0.28)
    c.values.update(
        track_ang_vel_z_exp=custom_track_ang_vel_z_exp(env, std, "base_velocity"),
        step_stall=stall,
        step_align=align * c.increment,
        step_pitch=pitch * c.increment,
        stop_leg_vel=leg * c.increment,
    )
    c.values["stop_slip"] *= 1 + c.increment
    ended = active & (~w.active | env.reset_buf.bool())
    c.align_integral = torch.where(active & (w.ticks == 1), 0.0, c.align_integral)
    c.align_integral += 0.10 * align * c.increment * env.step_dt
    c.window_stats[:11] += torch.stack(
        (
            ended,
            ended & (w.first > 0),
            ended & w.out,
            c.align_integral * ended,
            active,
            active & (w.blocked >= 3).any(1),
            after_hit,
            stall > 0,
            c.ready,
            c.ready & (energy >= 4),
            energy * c.ready,
        )
    ).sum(1)
    return c.values[key]
