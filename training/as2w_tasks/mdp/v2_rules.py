"""Tensor-only CTS v2 rules, independently testable without Isaac."""

import torch


def next_level(level, streak, passed, failed, stairs, last):
    """Two consecutive successes promote. A timeout breaks the streak only."""
    wins = torch.where(stairs & passed & ~failed, streak + 1, 0)
    promote = wins >= 2
    new_level = (level + promote.long() - failed.long()).clamp(0, last)
    return torch.where(stairs, new_level, 0), torch.where(promote, 0, wins)


def margin_cost(q, default, limits, relaxed):
    lower, upper = limits.unbind(-1)
    gap = torch.minimum(q - lower, upper - q)
    physical = (.12 - gap).relu().square()
    posture = ((q - default).abs() - .55).relu().square()
    return (physical + posture * (~relaxed[:, None])).sum(1)


class Layout:
    """Translate fixed materialized columns to per-environment lane geometry."""

    def __init__(self, terrain):
        gen = terrain.cfg.terrain_generator
        tiles = list(gen.sub_terrains.values())
        heights = tuple(float(h) for h in tiles[0].heights)
        if (len(heights) != gen.num_rows
                or any(tuple(float(h) for h in t.heights) != heights for t in tiles)
                or not gen.curriculum or tuple(gen.difficulty_range) != (0., 1.)):
            raise ValueError("Lane heights must match the full curriculum generator")
        col = terrain.terrain_types
        weights = torch.tensor([t.proportion for t in tiles], device=col.device)
        self.kind = torch.bucketize(col.float() / gen.num_cols + .001,
                                    weights.cumsum(0) / weights.sum(), right=True).clamp_max(len(tiles) - 1)
        self.flat = torch.tensor([t.empty for t in tiles], device=col.device)[self.kind]
        self.edge = torch.tensor([t.edge for t in tiles], device=col.device)[self.kind]
        self.tread = torch.tensor([t.tread for t in tiles], device=col.device)[self.kind]
        self.count = torch.tensor([0 if t.empty else int(t.count) for t in tiles], device=col.device)[self.kind]
        self.heights = torch.tensor(heights, device=col.device)
        self.signature = {
            "version": 2, "size": tuple(gen.size), "columns": gen.num_cols, "seed": gen.seed,
            "heights": heights,
            "tiles": tuple((k, t.proportion, t.empty, 0 if t.empty else int(t.count), t.edge, t.tread)
                           for k, t in gen.sub_terrains.items()),
        }

    def geometry(self, levels):
        return self.count, self.heights[levels].masked_fill(self.flat, 0.)
