"""Exercise role routing, signed permutations, budget and window boundaries."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from loco_rl.algorithms.ppo import PPO
from loco_rl.cts_mirror import Mirror
from loco_rl.gait_budget import V31Budget
from loco_rl.modules.cts_actor_critic import CTSActorCritic


def rays():
    return torch.cartesian_prod(torch.arange(-5, 6), torch.arange(-8, 9)).flip(1).float() / 10


def test_maps():
    m = Mirror(rays(), "cpu")
    for n in (16, 57, 255, 342):
        x = torch.randn(3, n)
        assert torch.equal(m(m(x)), x)
    c = m(torch.arange(255.0))
    assert c[[0, 2, 4, 7, 8, 9, 60, 76, 145, 246, 247, 251]].tolist() == [
        0,
        -2,
        -4,
        -7,
        -8,
        -12,
        230,
        246,
        145,
        76,
        248,
        252,
    ]
    h = torch.randn(3, 342)
    assert torch.equal(m(h).view(-1, 57), m(h.view(-1, 57)))


def build(distributed=False):
    net = CTSActorCritic(342, 255, 16, actor_hidden_dims=[32], critic_hidden_dims=[32])
    alg = PPO(
        net,
        num_mini_batches=2,
        distributed=distributed,
        mirror_rays=rays(),
        cts_mirror_coef=0.5,
        cts_mirror_distill=True,
    )
    alg.init_storage(8, 4, [342], [255], [16])
    alg.storage.teacher_mask = torch.arange(8) % 4 != 0
    with torch.inference_mode():
        for t in range(4):
            h, c = torch.randn(8, 342), torch.randn(8, 255)
            alg.act(h, c)
            alg.process_env_step(torch.randn(8), torch.arange(8) == t, {})
        alg.compute_returns(c)
    return alg


def test_gradients():
    alg = build()
    net = alg.actor_critic
    h, c = torch.randn(8, 342), torch.randn(8, 255)
    for n in (0, 6, 8):
        mask = torch.arange(8) < n
        net.zero_grad(set_to_none=True)
        mean = net._actor_mean((h, c, mask))
        alg.mirror_loss(h, c, mask, mean).backward()
        assert all(p.grad is None for p in net.student_encoder.parameters())
        assert any(p.grad.abs().sum() > 0 for p in net.teacher_encoder.parameters()) == bool(n)
        assert any(p.grad.abs().sum() > 0 for p in net.actor.parameters())
    saved = {k: v.clone() for k, v in net.state_dict().items()}
    alg._fit_student()
    assert {k.split(".")[0] for k, v in net.state_dict().items() if not torch.equal(v, saved[k])} == {
        "student_encoder"
    }


def worker(rank, url):
    import torch.distributed as dist
    from loco_rl.distributed import assert_synchronized

    torch.manual_seed(rank + 10)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        alg = build(True)
        alg.update()
        assert_synchronized(alg.actor_critic)
        assert alg.mirror_stats.min() > 0
    finally:
        dist.destroy_process_group()


def test_gloo(tmp_path):
    torch.multiprocessing.spawn(worker, args=((tmp_path / "dist").as_uri(),), nprocs=2)


def test_costs_and_budget():
    costs = runpy.run_path(str(ROOT / "training/as2w_tasks/mdp/gait_v3_1_rules.py"))["costs"]
    b = V31Budget(".", 0, "cpu")
    assert [b.remaining(i, 15000) for i in (0, 501, 15000)] == [15000, 14499, 0]
    assert [b.increment(i) for i in (0, 499, 999, 1500)] == [0.001, 0.5, 1.0, 1.0]
    w = SimpleNamespace(
        ticks=torch.tensor([20, 21, 25, 26, 2, 2]),
        first=torch.ones(6),
        out=torch.arange(6) == 4,
        axis=torch.tensor([[1.0, 0.0]] * 6),
    )
    active = torch.arange(6) < 5
    a, s, p, l, *_ = costs(
        w,
        active,
        torch.zeros_like(active),
        torch.ones(6, 2),
        w.axis,
        0.16 * w.axis,
        0.6 * torch.ones(6),
        torch.full((6,), 2.0),
        torch.ones(6, 12),
        active,
    )
    assert a.tolist() == l.tolist() == [4, 4, 4, 4, 4, 0]
    assert (s > 0).tolist() == [True, False, False, False, False, False]
    assert p.tolist() == [1, 1, 1, 0, 0, 0]


def test_reflection_agrees_with_runtime():
    np = pytest.importorskip("numpy")
    from simulation.gait_v31_diagnostics import mirror_history

    h = torch.randn(6, 57)
    np.testing.assert_array_equal(mirror_history(h.numpy()), Mirror(rays(), "cpu")(h).numpy())


def test_v31_save_restore_and_rejection(tmp_path):
    from loco_rl.curriculum_checkpoint import collect_curriculum, restore_curriculum

    term = SimpleNamespace(
        v2_signature={"kind": "gait_v3_1", "version": 1, "warmup": 1000}, streak=torch.tensor([0, 1])
    )
    terrain = SimpleNamespace(
        terrain_levels=torch.tensor([1, 2]),
        terrain_types=torch.arange(2),
        terrain_origins=torch.zeros(10, 2, 3),
        env_origins=torch.zeros(2, 3),
    )
    sim = SimpleNamespace(
        scene=SimpleNamespace(terrain=terrain),
        curriculum_manager=SimpleNamespace(cfg=SimpleNamespace(terrain_levels=SimpleNamespace(func=term))),
    )
    env = SimpleNamespace(unwrapped=sim, num_envs=2, reset=lambda: None)
    state = collect_curriculum(env, False)
    term.streak.zero_()
    terrain.terrain_levels.zero_()
    restore_curriculum(env, state, False)
    assert term.streak.tolist() == [0, 1] and terrain.terrain_levels.tolist() == [1, 2]
    for key, val in (("kind", "gait_v3"), ("warmup", 0)):
        old = state["terrain_signature"][key]
        state["terrain_signature"][key] = val
        with pytest.raises(ValueError):
            restore_curriculum(env, state, False)
        state["terrain_signature"][key] = old
