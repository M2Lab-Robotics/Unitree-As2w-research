"""CTS straight lanes. The mesh and the event tracker use the same row table."""

import numpy as np
import trimesh

HEIGHTS_CM = (2, 4, 6, 8, 9, 10, 11, 12, 14, 16)
STAGE_ONE_HEIGHTS = tuple(cm / 100 for cm in HEIGHTS_CM if cm <= 12)


def lane_mesh(difficulty, cfg):
    length, width = cfg.size
    row = min(int(difficulty * len(cfg.heights)), len(cfg.heights) - 1)
    height = cfg.heights[row]
    count = 0 if cfg.empty else cfg.count
    edges = [length / 2 + cfg.edge + k * cfg.tread for k in range(count)]
    bounds = [0., *edges, length]
    if count not in (0, 1, 3) or height <= 0 or min(np.diff(bounds)) <= 0:
        raise ValueError("Invalid straight lane")
    slabs = []
    for k, (start, end) in enumerate(zip(bounds, bounds[1:])):
        top = k * height
        slab = trimesh.creation.box(extents=(end - start, width, top + .1))
        slab.apply_translation(((start + end) / 2, width / 2, (top - .1) / 2))
        slabs.append(slab)
    return slabs, np.array([length / 2, width / 2, 0.])
