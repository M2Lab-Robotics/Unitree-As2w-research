"""Upper-landing rewards and a success-based single-step curriculum."""

from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg


class SingleStepCrossing(ManagerTermBase):
    """Track each wheel's first loaded contact on the upper landing."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.terrain = env.scene.terrain
        generator = self.terrain.cfg.terrain_generator
        tile = generator.sub_terrains["single_step"]
        self.edge = tile.step_distance
        self.tile_half_length = generator.size[0] / 2
        self.tile_half_width = generator.size[1] / 2
        self.heights = torch.tensor(tile.step_heights, device=env.device)
        self.crossed = torch.zeros((env.num_envs, 4), dtype=torch.bool, device=env.device)
        self.newly_crossed = torch.zeros_like(self.crossed)
        self.passed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self, env, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, wheel_radius: float,
    ) -> torch.Tensor:
        wheel_centres = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids]
        local_x, local_y, local_z = (wheel_centres - env.scene.env_origins[:, None, :]).unbind(dim=-1)
        top_z = self.heights[self.terrain.terrain_levels][:, None]
        on_landing = (
            (local_x > self.edge + 0.02)
            & (local_x < self.tile_half_length)
            & (local_y.abs() < self.tile_half_width)
            & ((local_z - wheel_radius - top_z).abs() < 0.025)
        )
        support = env.scene[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
        # This term runs after the base and hip contact terminations.
        safe = ~env.termination_manager.terminated
        landed = on_landing & support & safe[:, None]
        self.newly_crossed.copy_(landed & ~self.crossed)
        self.crossed |= landed
        self.passed.copy_(on_landing.all(dim=1) & (landed.sum(dim=1) >= 3) & safe)
        return self.passed

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.crossed[ids] = False
        self.newly_crossed[ids] = False
        self.passed[ids] = False


def single_step_landing_reward(env) -> torch.Tensor:
    crossing = env.termination_manager.get_term_cfg("step_success").func
    return crossing.newly_crossed.sum(dim=1).float() + 4.0 * crossing.passed


class SingleStepCurriculum(ManagerTermBase):
    """Advance after a completed crossing and report rates over completed episodes."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.attempts = torch.zeros((), dtype=torch.long, device=env.device)
        self.front_passes = torch.zeros_like(self.attempts)
        self.passes = torch.zeros_like(self.attempts)

    def __call__(self, env, env_ids, advance: bool = True) -> dict[str, torch.Tensor]:
        terrain = env.scene.terrain
        if env.common_step_counter > 0:
            crossing = env.termination_manager.get_term_cfg("step_success").func
            finished = env.reset_buf[env_ids]
            passed = crossing.passed[env_ids] & finished
            front_landed = crossing.crossed[env_ids, :2].all(dim=1) & finished
            self.attempts += finished.sum()
            self.front_passes += front_landed.sum()
            self.passes += passed.sum()
            if advance:
                move_up = passed & (terrain.terrain_levels[env_ids] < terrain.max_terrain_level - 1)
                terrain.update_env_origins(env_ids, move_up, finished & ~passed)
        attempts = self.attempts.clamp_min(1)
        return {
            "terrain_level": terrain.terrain_levels.float().mean(),
            "front_wheels_pass_rate": self.front_passes / attempts,
            "pass_rate": self.passes / attempts,
        }
