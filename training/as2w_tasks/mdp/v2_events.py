"""Pure tensor event tracker for straight +X, ascending CTS v2 lanes.

Call once between failure detection and automatic resets. Distances are in
metres relative to the lane origin. No privileged state enters actor inputs.
"""

import math

import torch


def wheel_centres(foot_pos, foot_quat, offsets=None):
    """Rotate each foot's local Y offset to the centre of its collision cylinder."""
    w, x, y, z = foot_quat.unbind(-1)
    axis = torch.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), -1)
    if offsets is None:
        axis[..., ::2, :] = -axis[..., ::2, :]
        return foot_pos + axis * .0546
    return foot_pos + axis * offsets[:, None]


def _body_up(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), -1)


class StepEvents:
    """Per-wheel, per-edge events. Times are 1-based control ticks, 0 means unseen.

    Wheel order is FR/FL/RR/RL. Quaternions use wxyz. Heights, counts, first
    edge positions and treads are vectors of length N, fixed until reset.
    Empty lanes have count=0 and use edge as their level finish line.
    """

    def __init__(self, num_envs, device, dt=0.02, max_steps=3, corridor_half_width=1.0):
        if num_envs < 1 or max_steps < 1 or dt <= 0 or corridor_half_width <= 0:
            raise ValueError("Expected positive batch size, step capacity, dt and corridor width")
        self.dt = dt
        self.width = corridor_half_width
        self.hold_ticks = math.ceil(1. / dt)
        self.window = math.ceil(.30 / dt)
        self.offsets = torch.tensor([-.0546, .0546, -.0546, .0546], device=device)
        self.indices = torch.arange(max_steps, device=device)
        self._state = []

        def zeros(*shape, dtype=torch.float32):
            value = torch.zeros((num_envs, *shape), device=device, dtype=dtype)
            self._state.append(value)
            return value

        self.ticks = zeros(dtype=torch.long)
        self.stable = zeros(dtype=torch.long)
        self.passed = zeros(dtype=torch.bool)
        self._started = zeros(dtype=torch.bool)
        self.outside = zeros(dtype=torch.bool)
        self.centres = zeros(4, 3)
        self.crossing, self.landing, self.clearance, self.active_lift = (zeros() for _ in range(4))
        self._base = zeros(3)
        self._prev_z, self._actual, self._target = (zeros(4) for _ in range(3))
        self._support = zeros(4, dtype=torch.bool)
        self._low = zeros(4, dtype=torch.bool)
        self._approached = zeros(4, max_steps, dtype=torch.bool)
        self.over, self.landed, self.lifted = (zeros(4, max_steps, dtype=torch.bool) for _ in range(3))
        self.peak_lift = zeros(4, max_steps)
        self.hold = zeros(4, max_steps, dtype=torch.long)
        self.longest_hold = zeros(4, max_steps, dtype=torch.long)
        self._ref_z, self._ref_q = (zeros(4, max_steps) for _ in range(2))
        self.contact_at, self.unload_at, self.command_at, self.lift_at, self.crossed_at, self.landed_at = (
            zeros(4, max_steps, dtype=torch.long) for _ in range(6)
        )
        self._last_unload, self._last_command = (zeros(4, max_steps, dtype=torch.long) for _ in range(2))

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        for value in self._state:
            value[rows] = 0

    @torch.no_grad()
    def update(self, base_pos, base_quat, hip_pos, foot_pos, foot_quat, force_z,
               calf_target, calf_actual, edge, height, tread, count, failed, *, base_vel=None):
        """Use post-physics poses and the filtered position target for that transition.

        force_z, calf_target and calf_actual are [N,4]. Failed rows receive
        neither credit nor success. Consume returned flags before reset().
        """
        self.ticks.add_(1)
        now = self.ticks[:, None, None]

        def stamp(state, mask):
            state.copy_(torch.where(mask & (state == 0), now, state))

        centres = wheel_centres(foot_pos, foot_quat, self.offsets)
        wx, wy, wz = centres.unbind(-1)
        bottom = wz - .086
        up = _body_up(base_quat)
        relative_z = ((centres - hip_pos) * up[:, None, :]).sum(-1)
        self.outside.copy_((base_pos[:, 1].abs() > self.width) | (wy.abs() > self.width).any(1))
        safe = ~failed.bool() & ~self.outside
        valid = (self.indices < count[:, None]) & (height[:, None] > 0)
        valid = (valid & safe[:, None])[:, None, :]
        dx = wx[:, :, None] - (edge[:, None] + tread[:, None] * self.indices)[:, None, :]
        self._approached |= valid & (dx < 0)
        # Only the current edge may earn lift credit; gate k>0 on having crossed k-1.
        prior_crossed = torch.ones_like(self.over)
        if self.over.shape[2] > 1:
            prior_crossed[:, :, 1:] = self.over[:, :, :-1]
        near = valid & self._approached & prior_crossed & ~self.over & (dx > -.20) & (dx <= .02)
        approach = valid & self._approached & prior_crossed & ~self.over & (dx > -.25) & (dx <= .02)
        lift_zone = valid & self._approached & prior_crossed & ~self.landed & (dx > -.25) & (dx <= .06)
        loaded = force_z > 2.
        low = force_z < 1.
        unloaded = self._support & low & self._low
        self._support.copy_(loaded | (self._support & ~unloaded))
        self._low.copy_(low)
        # Loaded near the riser is a contact proxy; net force cannot identify a mesh face.
        stamp(self.contact_at, near & (dx >= -.086) & loaded[:, :, None])
        unload = lift_zone & unloaded[:, :, None]
        stamp(self.unload_at, unload)
        self._last_unload.copy_(torch.where(unload, now, self._last_unload))
        supported = (loaded.sum(1, keepdim=True) - loaded.int()) >= 2

        # Compare to pre-command joint and hip geometry, not to a fixed world height.
        # A command precedes a response only when a later sample confirms shortening.
        recent = (self._last_command > 0) & (now - self._last_command <= self.window)
        requested = ((calf_target < self._target - .001) & (calf_target < self._actual - .001)
                     & (calf_target < calf_actual - .001))
        start = approach & ~recent & requested[:, :, None] & (now > 1)
        stamp(self.command_at, start)
        self._last_command.copy_(torch.where(start, now, self._last_command))
        self._ref_z.copy_(torch.where(start, self._prev_z[:, :, None], self._ref_z))
        self._ref_q.copy_(torch.where(start, self._actual[:, :, None], self._ref_q))
        released = (self._last_unload > 0) & (now - self._last_unload <= self.window)
        folded = (relative_z[:, :, None] - self._ref_z > .04) & (calf_actual[:, :, None] < self._ref_q - .01)
        active = lift_zone & recent & released & folded & (low & supported)[:, :, None]
        fresh = active & ~self.lifted
        self.active_lift.copy_(fresh.sum((1, 2)))
        # A later successful attempt must refer to its own command and unloading.
        self.command_at.copy_(torch.where(fresh, self._last_command, self.command_at))
        self.unload_at.copy_(torch.where(fresh, self._last_unload, self.unload_at))
        self.lifted |= active
        stamp(self.lift_at, active)

        # Peak tracking includes unsupported lifts so landing after a jump cannot
        # collect a stale increase. Only progressing, unloaded wheels earn credit.
        h = height[:, None, None]
        raised = (bottom[:, :, None] - h * self.indices).clamp_min(0)
        lift = torch.minimum(raised, h + .02) * near
        advancing = (wx > self.centres[:, :, 0]) & (base_pos[:, 0:1] > self._base[:, 0:1])
        eligible = (advancing & low & supported)[:, :, None] & (now > 1)
        self.clearance.copy_(((lift - self.peak_lift).clamp_min(0) * eligible).sum((1, 2)))
        torch.maximum(self.peak_lift, lift, out=self.peak_lift)

        crossed = valid & self._approached & (dx > .02)
        on_tread = (dx < tread[:, None, None]) | (self.indices + 1 == count[:, None, None])
        tolerance = (.45 * h).clamp_max(.025)
        landed = crossed & on_tread & loaded[:, :, None] & ((raised - h).abs() < tolerance)
        self.hold.copy_(torch.where(landed, self.hold + 1, 0))
        torch.maximum(self.longest_hold, self.hold, out=self.longest_hold)
        self.crossing.copy_((crossed & ~self.over).sum((1, 2)))
        self.landing.copy_((landed & ~self.landed).sum((1, 2)))
        self.over |= crossed
        self.landed |= landed
        stamp(self.crossed_at, crossed)
        stamp(self.landed_at, landed)

        finish = edge + (count - 1).clamp_min(0) * tread + .02
        arrived = (wx > finish[:, None]).all(1) & (base_pos[:, 0] > finish)
        top = (height * count)[:, None]
        top_tolerance = torch.where(count > 0, (.45 * height).clamp_max(.025), .025)
        on_top = loaded & ((bottom - top).abs() < top_tolerance[:, None])
        # Require an observed approach so a reset or spawn beyond the line never wins.
        self._started |= (base_pos[:, 0] < edge) & (wx < edge[:, None]).all(1)
        velocity = base_vel if base_vel is not None else (base_pos - self._base) / self.dt
        quiet = (velocity[:, :2].norm(dim=1) < .10) & (up[:, 2] > math.cos(math.radians(15)))
        settled = safe & self._started & arrived & quiet & (on_top.sum(1) >= 3)
        self.stable.copy_(torch.where(settled, self.stable + 1, 0))
        self.passed.copy_(self.stable >= self.hold_ticks)

        self.centres.copy_(centres)
        self._base.copy_(base_pos)
        self._prev_z.copy_(relative_z)
        self._target.copy_(calf_target)
        self._actual.copy_(calf_actual)
        return self.passed
