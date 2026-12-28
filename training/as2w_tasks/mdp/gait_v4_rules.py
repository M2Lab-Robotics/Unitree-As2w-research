"""Pure PyTorch V4 perception and bidirectional/downhill stair-window rules."""

import torch


def height_valid_from_rays(
    base_z: torch.Tensor,
    ray_hits_z: torch.Tensor,
    height_offset: float = 0.4,
    clip_limit: float = 1.0,
) -> torch.Tensor:
    """Build [N, 374] (height[187], valid[187]) checking finiteness BEFORE clipping."""
    if base_z.ndim == 1:
        base_z = base_z.unsqueeze(-1)
    raw = base_z - ray_hits_z - height_offset
    valid = torch.isfinite(ray_hits_z) & torch.isfinite(raw)
    clean = torch.where(valid, raw, torch.zeros_like(raw))
    height = clean.clamp(-clip_limit, clip_limit)
    return torch.cat((height, valid.to(height.dtype)), dim=-1)


class BidirStairWindow:
    """Bidirectional and downhill-ready stair window using positive step height."""

    def __init__(self, terrain):
        cols = terrain.terrain_types
        dev = cols.device
        self.special = torch.zeros_like(cols, dtype=torch.bool)
        self.active = self.special.clone()
        self.axis = torch.zeros((len(cols), 2), device=dev)
        self.dir_sign = torch.ones(len(cols), device=dev)
        self.ascent_sign = torch.ones(len(cols), device=dev)
        self.width = torch.where(cols < 80, 0.42, 0.28)
        self.edge = torch.where(cols < 80, 0.40, 0.68)
        self.height = torch.ones_like(self.edge)
        self.ticks = torch.zeros_like(cols, dtype=torch.long)
        self.hold = self.ticks.clone()
        self.passed = self.ticks.clone()
        self.first = self.ticks.clone()
        self.out = self.special.clone()
        self.blocked = torch.zeros_like(self.axis, dtype=torch.long)
        self.z = torch.zeros_like(self.axis)
        self.prev_z = self.z.clone()
        self.landing_impact = torch.zeros(len(cols), device=dev)
        self._lead_fwd = torch.tensor([0, 1], device=dev, dtype=torch.long)
        self._lead_rev = torch.tensor([2, 3], device=dev, dtype=torch.long)

    def reset(self, ids, special, axis, origin_z, dir_sign=None, ascent_sign=None):
        self.special[ids] = self.active[ids] = special
        self.axis[ids] = axis
        if dir_sign is None:
            self.dir_sign[ids] = 1.0
        else:
            self.dir_sign[ids] = dir_sign
        if ascent_sign is None:
            self.ascent_sign[ids] = 1.0
        else:
            self.ascent_sign[ids] = ascent_sign
        # Always use positive step height so convex downhill stairs keep positive contact tolerance.
        h = origin_z.abs() / torch.where(self.width[ids] > 0.3, 11.0, 15.0)
        self.height[ids] = torch.where(special, h.clamp_min(1e-4), 1.0)
        for field in (
            self.ticks,
            self.first,
            self.hold,
            self.passed,
            self.out,
            self.blocked,
            self.z,
            self.prev_z,
            self.landing_impact,
        ):
            field[ids] = 0

    def leading_indices(self) -> torch.Tensor:
        return torch.where(
            (self.dir_sign > 0)[:, None],
            self._lead_fwd.unsqueeze(0),
            self._lead_rev.unsqueeze(0),
        )

    def update(self, wheels, forces, body, velocity, wheel_speed, fell):
        self.ticks += self.active.long()
        x = (wheels[..., :2] * self.axis[:, None]).sum(-1)
        side = torch.stack((-self.axis[:, 1], self.axis[:, 0]), -1)
        y = (wheels[..., :2] * side[:, None]).sum(-1).abs()
        bottom = wheels[..., 2] - 0.086
        edge, width = self.edge[:, None], self.width[:, None]
        level = ((x - edge) / width).floor().add(1).clamp_min(0)
        corner = (y >= edge + level * width).any(1)
        limit = torch.where((self.passed == 0) & (self.width > 0.3), 0.35, 0.50)
        self.out |= self.active & (corner | ((body[:, :2] * side).sum(1).abs() > limit))
        valid = self.active & ~self.out & ~fell

        h = self.height[:, None]
        target_z = self.ascent_sign[:, None] * h * level
        tol = (0.45 * h).clamp_max(0.025)
        contact = (forces[..., 2] > 2) & ((bottom - target_z).abs() < tol)
        target = self.edge + self.passed * self.width
        clear = (x.amin(1) >= target + 0.02) & (contact.sum(1) >= 3)
        self.hold = torch.where(valid & clear, self.hold + 1, 0)
        event = self.hold == 5
        self.passed += event.long()
        self.hold.masked_fill_(event, 0)

        lead = self.leading_indices()
        lead_x = x.gather(1, lead)
        lead_bottom = bottom.gather(1, lead)
        lead_force_xy = forces[:, :, :2].gather(1, lead.unsqueeze(-1).expand(-1, -1, 2))
        lead_wheel_speed = wheel_speed.gather(1, lead)

        uphill = self.ascent_sign > 0
        opposing = (lead_force_xy * self.axis[:, None]).sum(-1) < -2
        wall0 = (
            opposing
            & (valid & uphill)[:, None]
            & ((lead_x - edge).abs() <= 0.106)
            & (lead_bottom < h + 0.01)
        )
        wall1 = (
            opposing
            & (valid & uphill)[:, None]
            & ((lead_x - (edge + width)).abs() <= 0.106)
            & (lead_bottom < 2 * h + 0.01)
        )
        hit = wall0.any(1) & (self.first == 0)
        self.first = torch.where(hit, self.ticks, self.first)
        vx = (velocity[:, :2] * self.axis).sum(1)
        stall = ((0.15 - vx) / 0.35).clamp(0, 1) * valid * uphill * (self.first > 0) * (self.ticks - self.first < 20)
        self.blocked = torch.where(wall0 | wall1, self.blocked + 1, 0)
        stuck = (self.blocked >= 3) & (lead_bottom - self.prev_z < 0.01) & (lead_bottom - self.z < 0.003)
        spin = ((0.086 * lead_wheel_speed.abs() - vx[:, None].abs() - 0.35).clamp(0, 1) * stuck).mean(1)
        self.prev_z, self.z = self.z, lead_bottom.clone()
        # Track vertical landing force peak for downhill diagnostics (no uphill riser-pinch penalty).
        self.landing_impact = torch.where(
            valid & ~uphill,
            forces[..., 2].amax(1).clamp_min(0.0),
            torch.zeros_like(self.landing_impact),
        )
        self.active = valid & (self.ticks < 300) & (self.passed < 2)
        return event.float(), stall, spin


def costs_v4(w, was_active, fell, body, forward, velocity, speed, pitch_rate, leg_dq, ready):
    """Direction-aware V4 costs: speed is always positive magnitude u > 0."""
    side = torch.stack((-w.axis[:, 1], w.axis[:, 0]), 1)
    travel_heading = w.dir_sign[:, None] * forward
    yaw = torch.atan2((travel_heading * side).sum(1), (travel_heading * w.axis).sum(1))
    lat = (body * side).sum(1)
    align = (yaw / 0.15).square().clamp_max(4) + (lat / 0.20).square().clamp_max(4)
    uphill = w.ascent_sign > 0
    contact = was_active & ~fell & ~w.out & uphill & (w.first > 0)
    age = w.ticks - w.first
    vx = (velocity * w.axis).sum(1)
    stall = ((0.4 * speed - vx) / 0.35).clamp(0, 1)
    pitch = ((pitch_rate.abs() - 0.6) / 0.8).clamp(0, 1).square()
    energy = leg_dq.square().sum(1)
    return (
        align * (was_active & ~fell),
        stall * contact * (age < 20),
        pitch * contact * (age < 25),
        energy.clamp_max(4) * ready,
        energy,
        contact & (age < 20),
    )
