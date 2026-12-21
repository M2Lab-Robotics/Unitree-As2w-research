"""Privileged observations and episode-local crossing progress for straight stair lanes."""
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def terrain_state(env, wheels: SceneEntityCfg, contacts: SceneEntityCfg):
    """Critic only. Approximate ground under each wheel by the closest scan sample."""
    robot = env.scene["robot"].data
    rays = env.scene["height_scanner"].data.ray_hits_w
    centres = robot.body_pos_w[:, wheels.body_ids]
    delta = rays[:, None, :, :2] - centres[:, :, None, :2]
    nearest = delta.square().sum(-1).nan_to_num(nan=1e6).argmin(-1)
    ground = rays[:, :, 2].gather(1, nearest)
    clearance = centres[:, :, 2] - 0.086 - ground
    loaded = env.scene[contacts.name].data.net_forces_w[:, contacts.body_ids, 2] > 1
    scan = robot.root_pos_w[:, 2:3] - rays[:, :, 2] - 0.4
    return torch.cat((scan, loaded.float(), clearance), dim=1).clamp(-1, 1).nan_to_num()


class LaneProgress(ManagerTermBase):
    """Update once, after contact terminations and before rewards and curriculum."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        gen = terrain.cfg.terrain_generator
        stairs = gen.sub_terrains["wide_up"]
        self.edge = stairs.edge
        self.heights = torch.tensor(stairs.heights, device=env.device)
        # Mirror TerrainGenerator's ordered column selection.
        types = list(gen.sub_terrains.values())
        weights = torch.tensor([t.proportion for t in types], device=env.device)
        column = terrain.terrain_types / gen.num_cols + 0.001
        kind = torch.bucketize(column, weights.cumsum(0) / weights.sum(), right=True)
        self.kind = kind
        self.direction = torch.tensor([getattr(t, "direction", 0) for t in types], device=env.device)[kind]
        self.tread = torch.tensor([getattr(t, "tread", 0.42) for t in types], device=env.device)[kind]
        self.peak = torch.zeros(env.num_envs, device=env.device)
        self.stalled = torch.zeros_like(self.peak)
        self.stable = torch.zeros_like(self.peak)
        self.lift = torch.zeros((env.num_envs, 4, 3), device=env.device)
        self.over = torch.zeros_like(self.lift, dtype=torch.bool)
        self.landed = torch.zeros_like(self.over)
        self.edges = self.edge + self.tread[:, None] * torch.arange(3, device=env.device)
        self.passed = torch.zeros_like(self.peak, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for state in (self.peak, self.stalled, self.stable, self.lift, self.over, self.landed, self.passed):
            state[ids] = 0

    def __call__(self, env, wheels: SceneEntityCfg, contacts: SceneEntityCfg):
        robot = env.scene["robot"].data
        origin = env.scene.env_origins
        x, y, _ = (robot.root_pos_w - origin).unbind(-1)
        wx, wy, wz = (robot.body_pos_w[:, wheels.body_ids] - origin[:, None]).unbind(-1)
        support = env.scene[contacts.name].data.net_forces_w[:, contacts.body_ids, 2] > 1
        safe = ~env.termination_manager.terminated & (wy.abs() < 1.95).all(1)
        h = self.heights[env.scene.terrain.terrain_levels]
        dx = wx[:, :, None] - self.edges[:, None, :]
        step = (dx >= 0).sum(-1)
        bottom = wz - 0.086
        top = self.direction[:, None] * step * h[:, None]
        loaded = support & ((bottom - top).abs() < 0.025)
        on_stairs = safe & (self.direction != 0)
        over = (dx > 0.02) & on_stairs[:, None, None]
        landing = self._landing(over, loaded, step)
        self.crossing = (over & ~self.over).sum((1, 2)).float()
        self.landing = (landing & ~self.landed).sum((1, 2)).float()
        self.over |= over
        self.landed |= landing

        # Reward new clearance only close to an uphill riser, once per wheel and edge.
        near = (dx > -0.14) & (dx < 0.02) & (self.direction > 0)[:, None, None]
        target = h[:, None, None]
        clearance = bottom[:, :, None] - target * torch.arange(3, device=x.device)
        lift = ((clearance - 0.005) / (target + 0.01)).clamp(0, 1) * near
        self.clearance = (lift - self.lift).clamp_min(0).sum((1, 2)) * safe
        torch.maximum(self.lift, lift, out=self.lift)

        cmd = env.command_manager.get_command("base_velocity")[:, 0]
        advance = (x - self.peak).clamp_min(0)
        self.progress = (advance / (env.step_dt * cmd.clamp_min(0.2))).clamp_max(1) * safe
        torch.maximum(self.peak, x, out=self.peak)
        self.stalled.copy_(torch.where((advance < 0.001) & (cmd > 0.15), self.stalled + 1, 0))
        self.stuck = (self.stalled > 25).float()

        return self._finish(env, wx, loaded, support, safe, x, y)

    def _landing(self, over, loaded, step):
        return over & loaded[:, :, None]

    def _finish(self, env, wx, loaded, support, safe, x, y):
        robot = env.scene["robot"].data
        complete = (wx > self.edges[:, -1:] + 0.12).all(1) & (loaded.sum(1) >= 3)
        steady = safe & (robot.projected_gravity_b[:, 2] < -0.90) & (y.abs() < 1.25)
        arrived = torch.where(self.direction != 0, complete, x > 2.3)
        self.stable.copy_(torch.where(steady & arrived, self.stable + 1, 0))
        self.passed.copy_(self.stable >= 8)
        return self.passed


def lane_signal(env, field: str):
    lane = env.termination_manager.get_term_cfg("lane_success").func
    return getattr(lane, field).float()


def lane_failure(env):
    x, y, _ = (env.scene["robot"].data.root_pos_w - env.scene.env_origins).unbind(-1)
    return (x < -1.5) | (x > 3.45) | (y.abs() > 1.55)


def failed(env):
    return (env.termination_manager.terminated & ~env.termination_manager.get_term_cfg("lane_success").func.passed).float()


class LaneCurriculum(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.counts = torch.zeros((2, 10, 2), device=env.device)

    def __call__(self, env, env_ids, advance: bool = True):
        terrain = env.scene.terrain
        lane = env.termination_manager.get_term_cfg("lane_success").func
        if env.common_step_counter:
            ids = env_ids[env.reset_buf[env_ids].bool()]
            levels = terrain.terrain_levels[ids]
            passed = lane.passed[ids]
            direction = lane.direction[ids]
            bins = levels + 10 * (direction < 0).long()
            data = torch.stack((direction != 0, passed & (direction != 0)), dim=1).float()
            self.counts.view(-1, 2).index_add_(0, bins, data)
            if advance:
                terrain.update_env_origins(ids, passed & (levels < terrain.max_terrain_level - 1), ~passed)
        rates = self.counts[:, :, 1] / self.counts[:, :, 0].clamp_min(1)
        result = {"level": terrain.terrain_levels.float().mean()}
        for i, name in enumerate(("up", "down")):
            totals = self.counts[i].sum(0)
            result[name + "_pass"] = totals[1] / totals[0].clamp_min(1)
            for j, cm in enumerate((1, 2, 3, 4, 6, 8, 10, 12, 14, 16)):
                result[f"{name}_{cm}cm"] = rates[i, j]
                result[f"{name}_{cm}cm_attempts"] = self.counts[i, j, 0].clone()
        return result
