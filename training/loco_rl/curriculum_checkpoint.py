"""Save the CTS v2 curriculum, without replaying the physics trajectory."""

from copy import deepcopy
from pathlib import Path
import yaml

import torch
import torch.distributed as dist


def v2_term(env):
    manager = getattr(env.unwrapped, "curriculum_manager", None)
    levels = getattr(getattr(manager, "cfg", None), "terrain_levels", None)
    term = getattr(levels, "func", None)
    return term if isinstance(getattr(term, "v2_signature", None), dict) else None


def _metadata(env, term, world_size):
    return {
        "schema_version": 1,
        "world_size": world_size,
        "num_envs_per_rank": env.num_envs,
        "terrain_signature": deepcopy(term.v2_signature),
    }


def check_save_schedule(env, save_interval):
    """Fail before learning if ranks would enter different checkpoint collectives."""
    term = v2_term(env)
    spec = None if term is None else (_metadata(env, term, dist.get_world_size()), save_interval)
    specs = [None] * dist.get_world_size()
    dist.all_gather_object(specs, spec)
    if any(other != spec for other in specs):
        raise ValueError("CTS v2 terrain or save interval differs across ranks")


def collect_curriculum(env, distributed):
    """Called by every worker at the same periodic and final save points."""
    term = v2_term(env)
    if term is None:
        return None
    terrain = env.unwrapped.scene.terrain
    local = {
        "terrain_levels": terrain.terrain_levels.detach().to("cpu", copy=True),
        "terrain_types": terrain.terrain_types.detach().to("cpu", copy=True),
        "curriculum_streak": term.streak.detach().to("cpu", copy=True),
    }
    if distributed:
        ranks = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(local, ranks, dst=0)
        if ranks is None:
            return None
    else:
        ranks = [local]
    return {**_metadata(env, term, len(ranks)), "ranks": ranks}


def _validate(env, term, state, rank, world_size):
    if not isinstance(state, dict):
        return "missing curriculum_state"
    for key, expected in _metadata(env, term, world_size).items():
        if state.get(key) != expected:
            return f"incompatible {key}"
    ranks = state.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != world_size or not isinstance(ranks[rank], dict):
        return "invalid rank data"
    terrain = env.unwrapped.scene.terrain
    local = ranks[rank]
    for key, current in (("terrain_levels", terrain.terrain_levels),
                         ("terrain_types", terrain.terrain_types),
                         ("curriculum_streak", term.streak)):
        saved = local.get(key)
        if not torch.is_tensor(saved) or saved.shape != current.shape or saved.dtype != current.dtype:
            return f"invalid {key}"
        if (saved < 0).any():
            return f"negative {key}"
    if (local["terrain_levels"] >= terrain.terrain_origins.shape[0]).any():
        return "terrain_levels exceed configured rows"
    # Commands and the teacher/student masks already depend on this column order.
    if not torch.equal(local["terrain_types"].to(terrain.terrain_types.device), terrain.terrain_types):
        return "terrain_types differ from current columns"
    return None


def migrate_gait(state, target, snapshot, iteration):
    """Only accept the reviewed V2 layout. Keep the caller's checkpoint immutable."""
    if not isinstance(state, dict) or not isinstance(state.get("terrain_signature"), dict):
        raise ValueError("Missing gait terrain signature")
    old = state["terrain_signature"]
    if old == target:
        return state
    expected = dict(target,kind="gait_v2")
    stairs = expected.pop("stairs")
    if target.get("kind") != "gait_v3" or old != expected or iteration != 14999:
        raise ValueError("Unsupported gait migration")
    with Path(snapshot).open() as stream:
        tiles = yaml.load(stream, Loader=yaml.BaseLoader)["scene"]["terrain"]["terrain_generator"]["sub_terrains"]
    for name, geometry in stairs.items():
        t = tiles[name]
        actual = (tuple(map(float,t["step_height_range"])),float(t["step_width"]),
                  float(t["platform_width"]),float(t["border_width"]))
        if actual != geometry or t["holes"].lower() != "false":
            raise ValueError(f"Changed stair geometry: {name}")
    migrated = deepcopy(state)
    migrated["terrain_signature"] = target
    for i, local in enumerate(migrated["ranks"]):
        c = local["terrain_types"]
        uphill = ((c >= 68) & (c < 80)) | ((c >= 88) & (c < 100))
        if (local["curriculum_streak"] < 0).any():
            raise ValueError("negative streak")
        local["curriculum_streak"][uphill] = 0
        print(f"[V2 -> V3] rank={i} uphill={uphill.sum().item()} "
              f"levels={local['terrain_levels'][uphill].bincount(minlength=10).tolist()}")
    return migrated


@torch.no_grad()
def restore_curriculum(env, state, distributed, reset=False):
    """Restore per-rank progression or explicitly restart at row zero."""
    term = v2_term(env)
    if term is None:
        if reset:
            raise ValueError("--reset-curriculum requires a CTS v2 curriculum")
        return
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    terrain = env.unwrapped.scene.terrain
    if reset:
        terrain.terrain_levels.zero_()
        term.streak.zero_()
        print(f"[CTS v2] rank={rank} reset curriculum to row zero (--reset-curriculum)")
    else:
        problem = _validate(env, term, state, rank, world_size)
        if distributed:
            # A single incompatible shard must stop *all* ranks before any reset.
            problems = [None] * world_size
            dist.all_gather_object(problems, problem)
            problem = next((f"rank {i}: {msg}" for i, msg in enumerate(problems) if msg), None)
        if problem:
            raise ValueError(f"Cannot resume CTS v2 curriculum ({problem}). "
                             "Use --reset-curriculum to explicitly restart at row zero.")
        local = state["ranks"][rank]
        terrain.terrain_levels.copy_(local["terrain_levels"])
        term.streak.copy_(local["curriculum_streak"])
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    # Isaac calls CurriculumManager.compute() even during the initial full reset.
    term.skip_next_update = True
    env.reset()
