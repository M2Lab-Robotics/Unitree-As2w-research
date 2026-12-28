"""Gait V3 only. No privileged state is exposed to the student."""

import math

import torch
from isaaclab.envs.mdp.events import randomize_rigid_body_material
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_from_euler_xyz

from .events import push_by_setting_velocity_subset
from .gait_v2 import GaitCommand, GaitCurriculum
from .gait_v3_rules import StairWindow, lateral_cost
from .v2_events import wheel_centres


class Command(GaitCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.window = StairWindow(env.scene.terrain)
        self.transitions = torch.zeros(7, device=env.device)
        self.speed = torch.zeros(env.num_envs, device=env.device)
        self.zero_ticks = torch.zeros_like(self.command_mode)
        self.anchor = torch.zeros_like(self.vel_command_b[:, :2])
        self.ready = torch.zeros_like(self.flat_envs)
        self.last_step = -1
        self.ramp = 1.0

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        prev = self.command_mode[ids]
        moving = self.vel_command_b[ids].any(1) & (self.command_counter[ids] > 0)
        super()._resample_command(ids)
        eligible = self.flat_envs[ids] & moving
        # The inherited sampler already has 6% stops.
        stop = eligible & (
            (self.command_mode[ids] == self.MODE_STOP)
            | (torch.rand(len(ids), device=self.device) < 0.19 / 0.94)
        )
        self.vel_command_b[ids[stop]] = 0
        self.command_mode[ids[stop]] = self.MODE_STOP
        self.transitions.index_add_(0, prev, stop.float())
        locked = ids[self.window.active[ids]]
        self.vel_command_b[locked] = 0
        self.vel_command_b[locked, 0] = self.speed[locked]
        self.command_mode[locked] = self.MODE_FORWARD
        self.time_left[locked] = 6.01


def reset_window(env, env_ids, probability):
    cmd = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    ids = env_ids
    special = cmd.uphill_stairs[ids] & (torch.rand(len(ids), device=env.device) < probability)
    direction = torch.randint(4, (len(ids),), device=env.device) * (math.pi / 2)
    axis = torch.stack((direction.cos(), direction.sin()), 1).round()
    cmd.window.reset(ids, special, axis, terrain.env_origins[ids, 2])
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
        yaw = direction[special] + torch.empty_like(roll).uniform_(-math.pi / 36, math.pi / 36)
        pose[:, 3:] = quat_from_euler_xyz(roll, pitch, yaw)
        robot.write_root_pose_to_sim(pose, env_ids=sub)
        cmd.speed[sub] = torch.empty_like(yaw).uniform_(0.35, 0.75)


def push(env, env_ids, velocity_range, no_push_ratio):
    active = env.command_manager.get_term("base_velocity").window.active
    push_by_setting_velocity_subset(env, env_ids[~active[env_ids]], velocity_range, no_push_ratio)


class WheelMaterials(randomize_rigid_body_material):
    """Cache the CPU buffer once. The only writer to robot material properties in V3."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buffer = self.asset.root_physx_view.get_material_properties()
        self.shapes = []
        for body in self.asset_cfg.body_ids:
            start = sum(self.num_shapes_per_body[:body])
            self.shapes.extend(range(start, start + self.num_shapes_per_body[body]))
        if len(self.shapes) < 4:
            raise ValueError("Missing wheel shapes")
        flat = self.material_buckets[:2000]
        flat[:, 0].uniform_(0.20, 0.80)
        flat[:, 1].uniform_(0.18, 0.70)
        flat[:, 1] = flat[:, 1].minimum(flat[:, 0])
        if cfg.params["num_buckets"] != 4000:
            raise ValueError("V3 assumes two pools of 2000 materials")
        self.mu = torch.zeros(env.num_envs, device=env.device)
        self.coverage = torch.zeros((2, 10, 6), dtype=torch.long)

    def __call__(
        self,
        env,
        env_ids,
        static_friction_range,
        dynamic_friction_range,
        restitution_range,
        num_buckets,
        asset_cfg,
        make_consistent,
    ):
        ids = env_ids.cpu()
        flat = env.command_manager.get_term("base_velocity").flat_envs[env_ids].cpu()
        index = torch.randint(2000, (len(ids),)) + 2000 * (~flat).long()
        sample = self.material_buckets[index]
        self.buffer[ids[:, None], self.shapes] = sample[:, None]
        self.asset.root_physx_view.set_material_properties(self.buffer, ids)
        self.mu[env_ids] = sample[:, 0].to(env.device)
        level = env.scene.terrain.terrain_levels[env_ids].cpu()
        bucket = (sample[:, 0] * 5).long().clamp_max(5)
        self.coverage.index_put_((flat.long(), level, bucket), torch.ones_like(level), accumulate=True)


def components(env, wheels, contacts, legs, key):
    """Compute all rewards once, independently of RewardManager traversal order."""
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
    was_active = w.active
    event, stall, spin = w.update(
        centres - origin[:, None],
        force,
        data.root_pos_w - origin,
        data.root_lin_vel_w,
        data.joint_vel[:, wheels.joint_ids],
        env.termination_manager.terminated,
    )
    # Resample on the command-manager tick following the end of the locked window.
    c.time_left.masked_fill_(was_active & ~w.active, 0.0)
    c.values = {
        "flat_stop_anchor": anchor * ready,
        "stop_pose": 0.65 * pose * ready * ~c.standing_envs * c.ramp,
        "stop_target": (target.abs() / 0.5).clamp_max(2).mean(1) * ready * c.ramp,
        "stop_slip": slip * ready * c.ramp,
        "step_pass": event * c.ramp / env.step_dt,
        "step_stall": stall * c.ramp,
        "step_spin": spin * c.ramp,
    }
    return c.values[key]


class Curriculum(GaitCurriculum):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.v2_signature.update(kind="gait_v3")
        gen = env.scene.terrain.cfg.terrain_generator
        if gen.num_cols != 100 or gen.num_rows != 10:
            raise ValueError("V3 requires the original 10x100 layout")
        self.v2_signature["stairs"] = {
            name: (tuple(t.step_height_range), t.step_width, t.platform_width, t.border_width)
            for name, t in gen.sub_terrains.items()
            if "stairs" in name
        }
        self.counts = torch.zeros((2, 5), device=env.device)

    def progression(self, cmd, ids, good, failed, low_score, complex_mask):
        w = cmd.window
        group = w.special[ids]
        passed = (w.passed[ids] == 2) & ~w.out[ids] & ~failed
        good &= ~group | passed
        down = complex_mask & (failed | low_score | (group & ~passed))
        up = good & (self.streak[ids] >= 1)
        values = torch.stack((cmd.uphill_stairs[ids], passed, w.out[ids], up, down), 1)
        self.counts.index_add_(0, group.long(), (values & cmd.uphill_stairs[ids, None]).float())
        return good, down
