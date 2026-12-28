"""Vectorized V3 geometry and control-boundary costs. No Isaac dependencies."""

import torch


def lateral_cost(centres, axle, com, velocity, omega, loads):
    cp = centres.clone()
    cp[..., 2] -= 0.086
    v = velocity + torch.linalg.cross(omega, cp - com)
    axis = torch.nn.functional.normalize(axle[..., :2], dim=-1)
    slip = (v[..., :2] * axis).sum(-1).abs()
    mask = loads > 10
    return ((slip / 0.03).clamp_max(2) * mask).sum(1) / mask.sum(1).clamp_min(1)


class StairWindow:
    """One state per environment. The window outcome persists through curriculum reset."""

    def __init__(self, terrain):
        cols = terrain.terrain_types
        self.special = torch.zeros_like(cols, dtype=torch.bool)
        self.active = self.special.clone()
        self.axis = torch.zeros((len(cols), 2), device=cols.device)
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

    def reset(self, ids, special, axis, origin_z):
        self.special[ids] = self.active[ids] = special
        self.axis[ids] = axis
        h = -origin_z / torch.where(self.width[ids] > 0.3, 11, 15)
        self.height[ids] = torch.where(special, h, 1.0)
        for field in (
            self.ticks,
            self.first,
            self.hold,
            self.passed,
            self.out,
            self.blocked,
            self.z,
            self.prev_z,
        ):
            field[ids] = 0

    def update(self, wheels, forces, body, velocity, wheel_speed, fell):
        self.ticks += self.active.long()
        x = (wheels[..., :2] * self.axis[:, None]).sum(-1)
        side = torch.stack((-self.axis[:, 1], self.axis[:, 0]), -1)
        y = (wheels[..., :2] * side[:, None]).sum(-1).abs()
        bottom = wheels[..., 2] - 0.086
        edge, width = self.edge[:, None], self.width[:, None]
        level = ((x - edge) / width).floor().add(1).clamp_min(0)
        # A wheel on a perpendicular wall may be high enough without crossing the intended edge.
        corner = (y >= edge + level * width).any(1)
        limit = torch.where((self.passed == 0) & (self.width > 0.3), 0.35, 0.50)
        self.out |= self.active & (corner | ((body[:, :2] * side).sum(1).abs() > limit))
        valid = self.active & ~self.out & ~fell
        h = self.height[:, None]
        contact = (forces[..., 2] > 2) & ((bottom - h * level).abs() < (0.45 * h).clamp_max(0.025))
        target = self.edge + self.passed * self.width
        clear = (x.amin(1) >= target + 0.02) & (contact.sum(1) >= 3)
        self.hold = torch.where(valid & clear, self.hold + 1, 0)
        event = self.hold == 5
        self.passed += event.long()
        self.hold.masked_fill_(event, 0)

        front = bottom[:, :2]
        opposing = (forces[:, :2, :2] * self.axis[:, None]).sum(-1) < -2
        wall0 = opposing & valid[:, None] & ((x[:, :2] - edge).abs() <= 0.106) & (front < h + 0.01)
        wall1 = opposing & valid[:, None] & ((x[:, :2] - (edge + width)).abs() <= 0.106) & (front < 2 * h + 0.01)
        hit = wall0.any(1) & (self.first == 0)
        self.first = torch.where(hit, self.ticks, self.first)
        vx = (velocity[:, :2] * self.axis).sum(1)
        stall = ((0.15 - vx) / 0.35).clamp(0, 1) * valid * (self.first > 0) * (self.ticks - self.first < 20)
        self.blocked = torch.where(wall0 | wall1, self.blocked + 1, 0)
        stuck = (self.blocked >= 3) & (front - self.prev_z < 0.01) & (front - self.z < 0.003)
        spin = ((0.086 * wheel_speed[:, :2].abs() - vx[:, None].abs() - 0.35).clamp(0, 1) * stuck).mean(1)
        self.prev_z, self.z = self.z, front.clone()
        self.active = valid & (self.ticks < 300) & (self.passed < 2)
        return event.float(), stall, spin
