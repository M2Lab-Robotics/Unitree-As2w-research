"""CPU-only CTS v2 checkpoint tests with independent terrain rows per rank."""

from datetime import timedelta
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
TRAINING = str(Path(__file__).resolve().parents[1] / "training")


class LaneEnv:
    num_envs = 3
    device = "cpu"

    def __init__(self, rank=0):
        self.unwrapped = self
        terrain = NS(terrain_origins=torch.arange(18).reshape(3, 2, 3).float(),
                     terrain_levels=torch.tensor([rank, rank + 1, 0]),
                     terrain_types=torch.tensor([0, 1, 1]),
                     env_origins=torch.zeros(3, 3))
        self.scene = NS(terrain=terrain)
        self.term = NS(v2_signature={"heights_cm": [2, 4, 6]}, skip_next_update=False,
                       streak=torch.tensor([rank, 0, 1]))
        self.curriculum_manager = NS(cfg=NS(terrain_levels=NS(func=self.term)))
        self.resets = 0

    def reset(self):
        assert self.term.skip_next_update
        self.term.skip_next_update = False
        terrain = self.scene.terrain
        torch.testing.assert_close(terrain.env_origins, terrain.terrain_origins[
            terrain.terrain_levels, terrain.terrain_types])
        self.resets += 1


def test_curriculum_snapshot_and_legacy_guard(monkeypatch):
    monkeypatch.syspath_prepend(TRAINING)
    from loco_rl.curriculum_checkpoint import collect_curriculum, restore_curriculum

    env = LaneEnv()
    state = collect_curriculum(env, False)
    env.term.streak.zero_()
    env.scene.terrain.terrain_levels.fill_(2)
    restore_curriculum(env, state, False)
    assert env.term.streak.tolist() == [0, 0, 1]
    assert env.scene.terrain.terrain_levels.tolist() == [0, 1, 0]
    assert env.resets == 1
    for mismatch in (None, dict(state, schema_version=0), dict(state, world_size=2),
                     dict(state, num_envs_per_rank=2), dict(state, terrain_signature={})):
        with pytest.raises(ValueError, match="--reset-curriculum"):
            restore_curriculum(env, mismatch, False)
    state["ranks"][0]["terrain_levels"][0] = 3
    with pytest.raises(ValueError, match="terrain_levels"):
        restore_curriculum(env, state, False)
    assert env.resets == 1
    restore_curriculum(env, None, False, reset=True)
    assert env.resets == 2
    assert not env.term.streak.any() and not env.scene.terrain.terrain_levels.any()
    del env.term.v2_signature
    assert collect_curriculum(env, False) is None
    restore_curriculum(env, None, False)
    assert env.resets == 2


def _rank_checkpoint(rank, folder):
    sys.path.insert(0, TRAINING)
    from torch import distributed as dist
    from loco_rl.curriculum_checkpoint import check_save_schedule, restore_curriculum
    from loco_rl.runners import OnPolicyRunner

    dist.init_process_group("gloo", init_method=(folder / "store").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        env = LaneEnv(rank)
        check_save_schedule(env, 100)
        with pytest.raises(ValueError, match="save interval"):
            check_save_schedule(env, 100 + rank)
        model = torch.nn.Linear(2, 1)
        runner = object.__new__(OnPolicyRunner)
        runner.env, runner.log_dir = env, str(folder)
        runner.distributed, runner.world_size, runner.rank = True, 2, rank
        runner.device, runner.logger_type = "cpu", "tensorboard"
        runner.tot_timesteps, runner.empirical_normalization = 42, False
        runner.alg = NS(actor_critic=model, optimizer=torch.optim.Adam(model.parameters()),
                        estimator_optimizer=None, rnd=None)
        for iteration in (100, 127):
            runner.current_learning_iteration = iteration
            runner._save_iteration()
            dist.barrier()
            path = folder / f"model_{iteration}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)["curriculum_state"]
            assert [s["terrain_levels"][0].item() for s in state["ranks"]] == [0, 1]
            env.scene.terrain.terrain_levels.zero_()
            env.term.streak.zero_()
            runner.load(path, load_optimizer=False)
            assert env.scene.terrain.terrain_levels.tolist() == [rank, rank + 1, 0]
            assert env.term.streak.tolist() == [rank, 0, 1]
            assert runner.current_learning_iteration == iteration + 1
        assert env.resets == 2
        state["ranks"][1]["terrain_types"].zero_()
        with pytest.raises(ValueError, match="rank 1: terrain_types"):
            restore_curriculum(env, state, True)
        assert env.resets == 2
        # Playback uses its independently chosen scene and environment count.
        runner.log_dir = None
        env.term.v2_signature = {}
        runner.load(path, load_optimizer=False)
        assert env.resets == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_rank_specific_resume(tmp_path):
    torch.multiprocessing.spawn(_rank_checkpoint, args=(tmp_path,), nprocs=2)
