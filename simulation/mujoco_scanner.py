"""Anti-self-hit yaw-aligned MuJoCo height scanner matching Isaac Lab ordering='xy'."""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np

GRID_NX = 17
GRID_NY = 11
SCAN_DIM = GRID_NX * GRID_NY
GRID_SIZE = (1.6, 1.0)
GRID_RES = 0.1
HEIGHT_OFFSET = 0.4
HEIGHT_CLIP = 1.0
TERRAIN_RAY_GROUP = 2
NON_WORLD_FALLBACK_GROUP = 3


def grid_xy() -> np.ndarray:
    """Return [187, 2] local (x, y) coordinates with k = 17 * iy + ix (center k=93)."""
    xs = np.linspace(-GRID_SIZE[0] / 2.0, GRID_SIZE[0] / 2.0, GRID_NX, dtype=np.float64)
    ys = np.linspace(-GRID_SIZE[1] / 2.0, GRID_SIZE[1] / 2.0, GRID_NY, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    return np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)


def mirror_scan_indices() -> np.ndarray:
    """Return [187] y-axis reflection index permutation k' = 17 * (10 - iy) + ix."""
    iy, ix = np.divmod(np.arange(SCAN_DIM, dtype=np.int64), GRID_NX)
    return (GRID_NY - 1 - iy) * GRID_NX + ix


def prepare_terrain_ray_groups(model: mj.MjModel) -> None:
    """Put static world terrain geoms in group 2 and move any non-world group-2 geoms aside."""
    non_world_g2 = (model.geom_bodyid != 0) & (model.geom_group == TERRAIN_RAY_GROUP)
    model.geom_group[non_world_g2] = NON_WORLD_FALLBACK_GROUP
    model.geom_group[model.geom_bodyid == 0] = TERRAIN_RAY_GROUP


class MuJoCoHeightScanner:
    """Cast 187 yaw-aligned downward rays hitting ONLY static world terrain geoms."""

    def __init__(self, model: mj.MjModel, base_name: str = "base_link", ray_height: float = 20.0):
        self.model = model
        self.base_id = model.body(base_name).id
        self.ray_height = float(ray_height)
        self.local_xy = grid_xy()
        self.geomgroup = np.zeros(6, dtype=np.uint8)
        self.geomgroup[TERRAIN_RAY_GROUP] = 1
        self._ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._geomid = np.array([-1], dtype=np.int32)
        prepare_terrain_ray_groups(self.model)

    def scan_world(self, data: mj.MjData) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (height[187], valid[187], non_world_hits)."""
        base_pos = data.xpos[self.base_id]
        yaw = math.atan2(float(data.xmat[self.base_id, 3]), float(data.xmat[self.base_id, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_xy = np.stack(
            (
                cy * self.local_xy[:, 0] - sy * self.local_xy[:, 1],
                sy * self.local_xy[:, 0] + cy * self.local_xy[:, 1],
            ),
            axis=-1,
        )
        start_z = float(base_pos[2]) + self.ray_height
        origins = np.empty((SCAN_DIM, 3), dtype=np.float64)
        origins[:, 0] = base_pos[0] + rot_xy[:, 0]
        origins[:, 1] = base_pos[1] + rot_xy[:, 1]
        origins[:, 2] = start_z

        height = np.zeros(SCAN_DIM, dtype=np.float32)
        valid = np.zeros(SCAN_DIM, dtype=np.float32)
        non_world_hits = 0
        for k in range(SCAN_DIM):
            dist = mj.mj_ray(
                self.model,
                data,
                origins[k],
                self._ray_dir,
                self.geomgroup,
                1,
                -1,
                self._geomid,
            )
            gid = int(self._geomid[0])
            if gid >= 0 and self.model.geom_bodyid[gid] != 0:
                non_world_hits += 1
                raise RuntimeError(f"Terrain ray {k} hit non-world geom {gid} (body {self.model.geom_bodyid[gid]})")
            if gid >= 0 and math.isfinite(dist) and dist >= 0.0:
                hit_z = start_z - dist
                raw = float(base_pos[2]) - hit_z - HEIGHT_OFFSET
                if math.isfinite(raw):
                    height[k] = np.float32(np.clip(raw, -HEIGHT_CLIP, HEIGHT_CLIP))
                    valid[k] = 1.0
        return height, valid, non_world_hits

    def scan_vector(self, data: mj.MjData, mode: str = "normal") -> np.ndarray:
        """Return [374] float32 (height[187], valid[187]) under the requested eval mode."""
        if mode == "zero_all":
            return np.zeros(SCAN_DIM * 2, dtype=np.float32)
        if mode == "flat_valid":
            out = np.zeros(SCAN_DIM * 2, dtype=np.float32)
            out[SCAN_DIM:] = 1.0
            return out
        height, valid, _ = self.scan_world(data)
        if mode == "normal":
            return np.concatenate((height, valid))
        if mode == "rear_masked":
            rear = self.local_xy[:, 0] < 0.0
            height[rear] = 0.0
            valid[rear] = 0.0
            return np.concatenate((height, valid))
        if mode == "wrong":
            # Flip x and y as a deterministic mismatched-map counterfactual.
            rev = np.arange(SCAN_DIM - 1, -1, -1)
            return np.concatenate((height[rev], valid[rev]))
        raise ValueError(f"Unknown scan mode: {mode!r}")
