"""CPU checks for the V3 event and resume contracts."""

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("v3_rules", ROOT / "training/as2w_tasks/mdp/gait_v3_rules.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)


def test_rolling_slip_and_air():
    p = torch.zeros(3, 4, 3)
    axis = p.clone()
    axis[:, :, 1] = 1
    vel = p.clone()
    vel[:, :, 0] = 0.86
    vel[1:, :, 1] = 0.03
    loads = torch.full((3, 4), 30.0)
    loads[2] = 0
    torch.testing.assert_close(
        rules.lateral_cost(p, axis, p, vel, axis * 10, loads), torch.tensor([0.0, 1.0, 0.0])
    )


def trial(n=1):
    w = rules.StairWindow(NS(terrain_types=torch.full((n,), 68)))
    w.reset(
        torch.arange(n),
        torch.ones(n, dtype=torch.bool),
        torch.tensor([[1.0, 0.0]]).expand(n, -1),
        torch.full((n,), -1.32),
    )
    p = torch.zeros(n, 4, 3)
    p[..., 2] = 0.086
    f = torch.zeros_like(p)
    f[..., 2] = 60

    def step():
        return w.update(
            p,
            f,
            torch.zeros(n, 3),
            torch.full((n, 3), 0.12),
            torch.full((n, 4), 19.0),
            torch.zeros(n, dtype=torch.bool),
        )

    return w, p, f, step


def test_face_and_stall():
    w, p, f, step = trial(3)
    p[:, :2, 0] = 0.32
    f[:, :2, 0] = -15
    p[1, :, 2] += 0.14
    for tick in range(21):
        p[2, :2, 2] += 0.004
        event, stall, spin = step()
        assert not event.any() and stall[1] == 0 and spin[2] == 0
        assert (stall[0] > 0) == (tick < 20)
        assert (spin[0] > 0) == (tick >= 2)
    assert w.first.tolist() == [1, 0, 1]


def test_step2_riser_spin_while_passed_zero():
    w, p, f, step = trial(1)
    # Front wheels blocked on step-2 riser while rear wheels are still behind edge (passed == 0).
    p[:, :2, 0] = 0.40 + 0.42 - 0.08
    p[:, :2, 2] = 0.086 + 0.12 + 0.02
    p[:, 2:, 0] = 0.30
    f[:, :2, 0] = -15
    for tick in range(5):
        event, stall, spin = step()
        assert not event.any()
        assert w.passed.item() == 0
        assert w.first.item() == 0 and stall.item() == 0
        assert (spin.item() > 0) == (tick >= 2)


def test_pass_once_corner_and_unfinished():
    w, p, f, step = trial(4)
    p[..., 0] = 0.45
    p[..., 2] += 0.12
    p[1, 3, 0] = 0.30
    p[2, 2, 1] = 0.85
    f[3, :, 2] = 0
    points = sum(step()[0] for _ in range(10))
    assert points.tolist() == [1, 0, 0, 0]
    p[..., 0] += 0.42
    p[..., 2] += 0.12
    p[2, 2, 1] = 0
    for _ in range(10):
        step()
    assert w.passed[0] == 2 and not w.active[0] and w.out[2] and w.passed[2] == 0
    w.ticks[3] = 299
    step()
    assert not w.active[3] and w.ticks[3] == 300


def test_resume_geometry_and_ramp(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "training"))
    from loco_rl.curriculum_checkpoint import migrate_gait
    from loco_rl.gait_budget import ramp

    assert [ramp(i) for i in (15000, 15009, 15019, 16000)] == [0.05, 0.5, 1.0, 1.0]
    target = {"kind": "gait_v3", "version": 1, "stairs": {"wide": ((0.02, 0.16), 0.42, 1.6, 0.4)}}
    shard = {
        "terrain_types": torch.tensor([12, 68, 88]),
        "terrain_levels": torch.tensor([0, 3, 9]),
        "curriculum_streak": torch.ones(3, dtype=torch.long),
    }
    src = {"terrain_signature": {"kind": "gait_v2", "version": 1}, "ranks": [shard]}
    snapshot = tmp_path / "env.yaml"
    snapshot.write_text("""scene:
  terrain:
    terrain_generator:
      sub_terrains:
        wide: {step_height_range: [0.02, 0.16], step_width: 0.42, platform_width: 1.6, border_width: 0.4, holes: false}
""")
    new = migrate_gait(src, target, snapshot, 14999)
    assert new["ranks"][0]["curriculum_streak"].tolist() == [1, 0, 0]
    assert shard["curriculum_streak"].sum() == 3
    assert migrate_gait(new, target, snapshot, 15001) is new
    snapshot.write_text(snapshot.read_text().replace("0.42", "0.28"))
    with pytest.raises(ValueError, match="geometry"):
        migrate_gait(src, target, snapshot, 14999)


def rank_check(rank, folder):
    sys.path.insert(0, str(ROOT / "training"))
    from loco_rl.gait_budget import Budget
    from loco_rl.runners import OnPolicyRunner
    from test_v2_resume import LaneEnv
    from torch import distributed as dist

    dist.init_process_group("gloo", init_method=(folder / "store").as_uri(), rank=rank, world_size=2)
    try:
        env = LaneEnv(rank)
        env.term.v2_signature = {"kind": "gait_v3", "version": 1, "stairs": {}}
        model = torch.nn.Linear(2, 1)
        r = object.__new__(OnPolicyRunner)
        r.env, r.rank, r.world_size, r.log_dir, r.distributed = env, rank, 2, str(folder), True
        r.device, r.logger_type, r.tot_timesteps, r.empirical_normalization = "cpu", "tensorboard", 0, False
        r.alg = NS(
            actor_critic=model,
            optimizer=torch.optim.Adam(model.parameters()),
            estimator_optimizer=None,
            rnd=None,
        )
        r.gait_budget = Budget(folder, time.monotonic(), "cpu")
        assert r.gait_budget.decision(15000, 1, [float("nan") if rank else 0], True) == "nonfinite"
        if not rank:
            (folder / "STOP").touch()
        assert r.gait_budget.decision(15250, 1, [0], True) == "STOP"
        r.current_learning_iteration = 15250
        r._save_iteration()
        dist.barrier()
        assert not list(folder.glob("*.partial"))
        r.load(folder / "model_15250.pt")
        assert r.current_learning_iteration == 15251 and env.resets == 1
    finally:
        dist.destroy_process_group()


def test_two_rank_budget(tmp_path):
    torch.multiprocessing.spawn(rank_check, args=(tmp_path,), nprocs=2)


def real_restore(rank, folder, checkpoint):
    sys.path.insert(0, str(ROOT / "training"))
    import onnxruntime as ort
    import yaml
    from loco_rl.algorithms import PPO
    from loco_rl.modules.cts_actor_critic import CTSActorCritic
    from loco_rl.runners import OnPolicyRunner
    from test_v2_resume import LaneEnv
    from torch import distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(folder / "resume").as_uri(), rank=rank, world_size=2)
    try:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        meta = saved["curriculum_state"]
        shard = meta["ranks"][rank]
        env = LaneEnv(rank)
        env.num_envs = 2048
        t = env.scene.terrain
        t.terrain_origins = torch.zeros(10, 100, 3)
        t.env_origins = torch.zeros(2048, 3)
        t.terrain_types = (torch.arange(2048) * 100 // 2048).to(shard["terrain_types"])
        t.terrain_levels = torch.zeros_like(shard["terrain_levels"])
        env.term.streak = torch.zeros_like(shard["curriculum_streak"])
        stairs = {
            f"{width}_stairs{inv}": ((0.02, 0.16), depth, 1.6, 0.4)
            for width, depth in (("wide", 0.42), ("narrow", 0.28))
            for inv in ("", "_inv")
        }
        env.term.v2_signature = dict(meta["terrain_signature"], kind="gait_v3", stairs=stairs)
        cfg = yaml.safe_load((checkpoint.parent / "params/agent.yaml").read_text())["policy"]
        cfg.pop("class_name")
        policy = CTSActorCritic(342, 255, 16, **cfg)
        runner = object.__new__(OnPolicyRunner)
        runner.env, runner.rank, runner.world_size, runner.log_dir, runner.distributed = (
            env,
            rank,
            2,
            str(folder),
            True,
        )
        runner.device, runner.empirical_normalization = "cpu", False
        runner.alg = PPO(policy, device="cpu", distributed=True)
        runner.load(checkpoint)
        assert runner.current_learning_iteration == 15000
        assert runner.alg.learning_rate == pytest.approx(0.00022222222222222223)
        assert runner.alg.estimator_optimizer.param_groups[0]["lr"] == 0.001
        torch.testing.assert_close(t.terrain_levels, shard["terrain_levels"])
        c = t.terrain_types
        up = ((c >= 68) & (c < 80)) | (c >= 88)
        assert up.sum() == 491 and not env.term.streak[up].any()
        torch.testing.assert_close(env.term.streak[~up], shard["curriculum_streak"][~up])
        session = ort.InferenceSession(str(folder / "policy.onnx"), providers=["CPUExecutionProvider"])
        obs = torch.linspace(-1, 1, 342).reshape(1, -1)
        onnx = session.run(None, {"observation": obs.numpy()})[0]
        torch.testing.assert_close(policy(obs), torch.as_tensor(onnx), atol=1e-5, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_local_14999_restore(tmp_path):
    import subprocess

    checkpoint = ROOT / "logs/rsl_rl/cts-v2-gait/2026-12-24_09-31-25_deploy_15k/model_14999.pt"
    if not checkpoint.exists():
        pytest.skip("local experiment only")
    pytest.importorskip("onnxruntime")
    subprocess.run(
        [
            sys.executable,
            "training/scripts/export_policy.py",
            str(checkpoint),
            "--output",
            str(tmp_path / "policy.onnx"),
        ],
        cwd=ROOT,
        check=True,
    )
    torch.multiprocessing.spawn(real_restore, args=(tmp_path, checkpoint), nprocs=2)
