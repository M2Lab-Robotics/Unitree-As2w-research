"""Isaac adapters for blind, forward-only CTS step lanes."""
import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass

from .v2_events import StepEvents, wheel_centres
from .v2_rules import Layout, margin_cost, next_level


class StepCommand(UniformVelocityCommand):
    """One speed per episode. Brake when the last wheel clears the finish."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.layout = Layout(env.scene.terrain)
        self.flat_envs = self.layout.flat
        self.standing_envs = torch.zeros_like(self.flat_envs)
        self.braking = torch.zeros_like(self.flat_envs)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.braking[env_ids] = False

    def _update_command(self):
        lane = self._env.termination_manager.get_term_cfg("lane_success").func
        self.braking |= lane.finished
        self.vel_command_b[self.braking] = 0.


@configclass
class StepCommandCfg(UniformVelocityCommandCfg):
    class_type = StepCommand


def terrain_state(env, wheels, contacts):
    """187 ray samples, four load flags and four clearances, critic only."""
    data = env.scene["robot"].data
    rays = env.scene["height_scanner"].data.ray_hits_w
    ids = wheels.body_ids
    centres = wheel_centres(data.body_pos_w[:, ids], data.body_quat_w[:, ids])
    delta = rays[:, None, :, :2] - centres[:, :, None, :2]
    nearest = delta.square().sum(-1).nan_to_num(nan=1e6).argmin(-1)
    clearance = centres[:, :, 2] - .086 - rays[:, :, 2].gather(1, nearest)
    loaded = env.scene[contacts.name].data.net_forces_w[:, contacts.body_ids, 2] > 1.
    scan = data.root_pos_w[:, 2:3] - rays[:, :, 2] - .4
    return torch.cat((scan, loaded.float(), clearance), 1).clamp(-1., 1.).nan_to_num()


def joint_margin(env, legs, relax_uphill: bool):
    data = env.scene["robot"].data
    flat = env.command_manager.get_term("base_velocity").flat_envs
    ids = legs.joint_ids
    return margin_cost(data.joint_pos[:, ids], data.default_joint_pos[:, ids],
                       data.soft_joint_pos_limits[:, ids], ~flat & relax_uphill)


class LaneSuccess(ManagerTermBase):
    """Run after physical failures and before lane exits. Snapshot before auto-reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.layout = env.command_manager.get_term("base_velocity").layout
        self.events = StepEvents(env.num_envs, env.device, env.step_dt)
        self.finished = torch.zeros_like(self.events.passed)
        self.exit = torch.zeros_like(self.finished)
        self.x_limit = env.scene.terrain.cfg.terrain_generator.size[0] / 2 - .15
        self.last = {k: torch.zeros_like(self.finished) for k in
                     ("passed", "lateral", "back", "overshoot", "fell")}
        self.last.update({k: torch.zeros_like(self.events.ticks) for k in
                          ("active_lift", "contacts", "landing", "count")})
        self.last["height"] = torch.zeros_like(self.events.landing)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.events.reset(ids)
        self.finished[ids] = False
        self.exit[ids] = False

    def __call__(self, env, wheels, contacts, hips, calves):
        data = env.scene["robot"].data
        origin = env.scene.env_origins
        layout = self.layout
        count, height = layout.geometry(env.scene.terrain.terrain_levels)
        body = data.root_pos_w - origin
        feet = wheels.body_ids
        force = env.scene[contacts.name].data.net_forces_w[:, contacts.body_ids, 2]
        target = env.action_manager.get_term("leg_joint_pos").processed_actions[:, 2::3]
        ev = self.events
        fell = env.termination_manager.terminated
        passed = ev.update(
            body, data.root_quat_w, data.body_pos_w[:, hips.body_ids] - origin[:, None],
            data.body_pos_w[:, feet] - origin[:, None], data.body_quat_w[:, feet],
            force, target, data.joint_pos[:, calves.joint_ids], layout.edge, height,
            layout.tread, count, fell, base_vel=data.root_lin_vel_w,
        )
        wx = ev.centres[:, :, 0]
        back = (wx.amin(1) < -1.) | (body[:, 0] < -1.)
        overshoot = (wx.amax(1) > self.x_limit) | (body[:, 0] > self.x_limit)
        self.exit.copy_((ev.outside | back | overshoot) & ~fell)
        passed &= ~self.exit
        line = layout.edge + (count - 1).clamp_min(0) * layout.tread + .02
        self.finished.copy_((wx.amin(1) > line) & (body[:, 0] > line))
        # Save terminal values for the curriculum and first-episode evaluator.
        # Do not retain a view of the termination buffer (subsequent terms mutate it).
        ended = fell | self.exit | passed | env.termination_manager.time_outs
        values = dict(passed=passed, fell=fell, lateral=self.exit & ev.outside,
                      back=self.exit & ~ev.outside & back,
                      overshoot=self.exit & ~ev.outside & ~back & overshoot,
                      active_lift=ev.lifted.sum((1, 2)), contacts=(ev.contact_at > 0).sum((1, 2)),
                      landing=ev.landed.sum((1, 2)), count=count, height=height)
        for key, value in values.items():
            self.last[key].copy_(torch.where(ended, value, self.last[key]))
        return passed


def outside_lane(env):
    return env.termination_manager.get_term_cfg("lane_success").func.exit


class StepCurriculum(ManagerTermBase):
    """Progress using completed routes, not radial displacement or tracking scores."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        gen = env.scene.terrain.cfg.terrain_generator
        layout = env.command_manager.get_term("base_velocity").layout
        self.v2_signature = layout.signature
        self.skip_next_update = False
        self.sub_terrain_names = list(gen.sub_terrains)
        self.terrain_kind = layout.kind
        self.streak = torch.zeros_like(layout.kind)
        self.last_tracking = torch.zeros(env.num_envs, device=env.device)
        self.has_episode = torch.zeros_like(layout.flat)
        self.by_row = self.last_tracking.new_zeros((env.num_envs, gen.num_rows, 2))
        self.window_by_row = torch.zeros_like(self.by_row)
        self.totals = {k: torch.zeros_like(self.last_tracking) for k in
                       ("attempts", "passed", "lateral", "back", "overshoot", "fell",
                        "active_lift", "contacts", "landing")}
        self.window_totals = {k: torch.zeros_like(self.last_tracking) for k in self.totals}

    def pop_window(self):
        """Return counts accumulated since the previous diagnostic read and clear them."""
        totals = {k: v.clone() for k, v in self.window_totals.items()}
        by_row = self.window_by_row.clone()
        for v in self.window_totals.values():
            v.zero_()
        self.window_by_row.zero_()
        return totals, by_row

    def __call__(self, env, env_ids, advance: bool = True):
        terrain = env.scene.terrain
        if self.skip_next_update or not env.common_step_counter:
            self.skip_next_update = False
            return {}
        ids = env_ids[env.reset_buf[env_ids].bool()]
        lane = env.termination_manager.get_term_cfg("lane_success").func
        last = lane.last
        duration = (env.episode_length_buf[ids] * env.step_dt).clamp_min(env.step_dt)
        scores = []
        for name in ("track_lin_vel_x_exp", "track_lin_vel_y_exp", "track_ang_vel_z_exp"):
            weight = env.reward_manager.get_term_cfg(name).weight
            scores.append(env.reward_manager._episode_sums[name][ids] / (duration * weight))
        self.last_tracking[ids] = torch.stack(scores, dim=1).amin(dim=1)
        self.has_episode[ids] = True
        for name, values in self.totals.items():
            inc = 1 if name == "attempts" else last[name][ids]
            values[ids] += inc
            self.window_totals[name][ids] += inc
        # Attribute attempts to the lane before a promotion or demotion.
        stairs = ids[~lane.layout.flat[ids]]
        rows = terrain.terrain_levels[stairs]
        self.by_row[stairs, rows, 0] += 1
        self.by_row[stairs, rows, 1] += last["passed"][stairs]
        self.window_by_row[stairs, rows, 0] += 1
        self.window_by_row[stairs, rows, 1] += last["passed"][stairs]
        if advance:
            levels = terrain.terrain_levels
            levels[ids], self.streak[ids] = next_level(
                levels[ids], self.streak[ids], last["passed"][ids],
                env.termination_manager.terminated[ids], ~lane.layout.flat[ids],
                terrain.max_terrain_level - 1)
            terrain.env_origins[ids] = terrain.terrain_origins[levels[ids], terrain.terrain_types[ids]]
        return {}
