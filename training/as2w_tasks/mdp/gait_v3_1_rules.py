"""Costs evaluated once per control tick."""

import torch


def costs(w, was_active, fell, body, forward, velocity, speed, pitch_rate, leg_dq, ready):
    side = torch.stack((-w.axis[:, 1], w.axis[:, 0]), 1)
    yaw = torch.atan2((forward * side).sum(1), (forward * w.axis).sum(1))
    lat = (body * side).sum(1)
    align = (yaw / 0.15).square().clamp_max(4) + (lat / 0.20).square().clamp_max(4)
    contact = was_active & ~fell & ~w.out & (w.first > 0)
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
