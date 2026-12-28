"""CTS routing, gradient ownership, distributed update and exported student."""
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def training_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "training"))


def test_rank_zero_logging_releases_previous_rollouts(monkeypatch, tmp_path):
    import weakref
    from unittest.mock import Mock
    from loco_rl.runners import on_policy_runner as runner

    # Simulate the rank-zero copy made by gather_training_metrics.
    monkeypatch.setattr(runner, "gather_training_metrics", dict)
    monkeypatch.setattr(runner, "store_code_state", lambda *args: [])
    monkeypatch.setattr(runner, "assert_synchronized", lambda model: None)
    monkeypatch.setattr(runner.dist, "barrier", lambda: None)
    observations = []

    def step(actions):
        obs = torch.zeros(1, 2)
        observations.append(weakref.ref(obs))
        return obs, torch.zeros(1), torch.zeros(1), {"observations": {}}

    env = Mock(num_envs=1, device="cpu")
    env.get_observations.return_value = (torch.zeros(1, 2), {"observations": {}})
    env.step = step
    alg = Mock(cts=False, rnd=None, mean_velocity_loss=None, mean_swap_loss=None)
    alg.act = lambda obs, critic: torch.zeros(1, 1)
    alg.process_env_step = lambda *args: None
    alg.compute_returns = lambda obs: None
    alg.update.return_value = (0., 0., 0., None, None, 0.)
    worker = Mock(rank=0, distributed=True, device="cpu", env=env, alg=alg,
                  log_dir=str(tmp_path), current_learning_iteration=0, tot_timesteps=0,
                  num_steps_per_env=1, save_interval=100, logger_type="tensorboard")
    worker.obs_normalizer = lambda obs: obs

    def check_metrics(metrics):
        assert all(ref() is None for ref in observations[:-1])

    worker.log = check_metrics
    runner.OnPolicyRunner.learn(worker, 4)
    assert len(observations) == 4


def test_strata():
    from loco_rl.modules.cts_actor_critic import teacher_mask

    col = torch.arange(2048) * 100 // 2048
    for rank in (0, 1):
        mask = teacher_mask(col, col < 15, col < 45, 42, rank)
        assert mask.sum() == 1536
        assert mask[col < 15].sum() == 231
        assert mask[(col >= 15) & (col < 45)].sum() == 461 - rank
        assert torch.equal(mask, teacher_mask(col, col < 15, col < 45, 42, rank))
        assert torch.bincount(col[~mask], minlength=100).min() >= 5


def rollout(distributed=False):
    from loco_rl.modules.cts_actor_critic import CTSActorCritic
    from loco_rl.algorithms.ppo import PPO

    net = CTSActorCritic(342, 255, 16, actor_hidden_dims=[32], critic_hidden_dims=[32])
    alg = PPO(net, num_mini_batches=2, distributed=distributed)
    alg.init_storage(8, 4, [342], [255], [16])
    buf = alg.storage
    buf.teacher_mask = torch.arange(8) % 4 != 0
    with torch.inference_mode():
        for t in range(4):
            history, state = torch.randn(8, 342), torch.randn(8, 255)
            history[:, 0] = state[:, 57] = t
            alg.act(history, state)
            alg.process_env_step(torch.randn(8), torch.arange(8) == t, {})
        alg.compute_returns(state)
    return alg


def test_routing_and_isolation():
    alg = rollout()
    net = alg.actor_critic
    for h, c, a, _, _, _, old, *rest in alg.storage.mini_batch_generator(2, 1):
        mask = rest[-1]
        net.act((h, c, mask))
        torch.testing.assert_close(net.get_actions_log_prob(a), old.flatten())
        torch.testing.assert_close(net.action_mean[~mask], net.act_inference(h[~mask]))
        net.action_mean.sum().backward()
        assert all(p.grad is None for p in net.student_encoder.parameters())
        assert all(p.grad is not None for p in net.teacher_encoder.parameters())
    pairs = []
    net.teacher_encoder.register_forward_pre_hook(lambda m, args: pairs.append(args[0][:, 0]))
    def check_pair(m, args):
        torch.testing.assert_close(args[0][:, 0], pairs.pop())
    net.student_encoder.register_forward_pre_hook(check_pair)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    alg._fit_student()
    changed = {k.split(".")[0] for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {"student_encoder"}


def worker(rank, url):
    import torch.distributed as dist
    from loco_rl.distributed import assert_synchronized

    torch.set_num_threads(1)
    torch.manual_seed(10 + rank)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        alg = rollout(True)
        alg.update()
        assert_synchronized(alg.actor_critic)
    finally:
        dist.destroy_process_group()


def test_two_workers(tmp_path):
    torch.multiprocessing.spawn(worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def test_export(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    from loco_rl.modules.cts_actor_critic import CTSActorCritic

    net = CTSActorCritic(342, 255, 16, actor_hidden_dims=[512, 256, 128])
    ckpt, out = tmp_path / "model.pt", tmp_path / "student.onnx"
    torch.save({"model_state_dict": net.state_dict(), "cts_norm": "l2"}, ckpt)
    subprocess.run([sys.executable, ROOT / "training/scripts/export_policy.py", ckpt,
                    "--config", ROOT / "deploy/configs/as2w.yaml", "--output", out], check=True)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert b"teacher_encoder" not in out.read_bytes()
    for _ in range(4):
        h = torch.randn(1, 342)
        result = session.run(None, {"observation": h.numpy()})[0]
        torch.testing.assert_close(torch.from_numpy(result), net.act_inference(h), atol=1e-4, rtol=0)


def test_stair_finish_requires_four_wheels_and_hold():
    from types import SimpleNamespace as NS
    from training.scripts.eval_benchmark import Trial

    data = NS(root_pos_w=torch.zeros(4, 3), body_pos_w=torch.zeros(4, 4, 3))
    tile = NS(border_width=2.4, step_height_range=(.02, .12))
    gen = NS(size=(14., 14.), sub_terrains={"wide_stairs": tile})
    class Scene:
        terrain = NS(cfg=NS(terrain_generator=gen))
        env_origins = torch.zeros(4, 3)

        def __getitem__(self, key):
            return NS(data=data, find_bodies=lambda names: (list(range(4)), names))

    sim = NS(scene=Scene(), cfg=NS(wheel_joint_names=[]), step_dt=.02, num_envs=4, device="cpu")
    trial = Trial(sim, NS(terrain="wide_stairs", level=2))
    active = torch.ones(4, dtype=torch.bool)
    oob = torch.zeros_like(active)
    data.root_pos_w[:, 0] = 5.
    data.body_pos_w[..., 0] = 5.
    data.body_pos_w[1, 3, 0] = 4.5
    data.root_pos_w[2, 1] = 2.
    trial.update(active, oob, 1)
    active[3] = False  # fell just after crossing
    for step in range(2, 52):
        trial.update(active, oob, step)
    assert trial.success.tolist() == [True, False, False, False]
    assert oob.tolist() == [False, False, True, False]
    report = trial.report(torch.tensor([False, False, False, True]), oob)
    assert [report[key] for key in ("success", "out_of_bounds", "timeout", "falls")] == [1] * 4
