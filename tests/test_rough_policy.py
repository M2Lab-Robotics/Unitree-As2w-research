"""Training environment tests for blind inference and isolated estimator updates."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_rough_gradient_isolation_and_export(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    from loco_rl.modules.history_actor_critic import HistoryActorCritic, RoughActorCritic

    model = RoughActorCritic(342, 255, 16)
    history = torch.randn(32, 342)
    actions = model.act_inference(history)
    assert actions.shape == (32, 16)
    actions.square().mean().backward()
    assert all(p.grad is None for p in model.estimator_modules().parameters())
    model.zero_grad(set_to_none=True)
    velocity, swap = model.estimator_losses(history, torch.randn(32, 60))
    (velocity + swap).backward()
    assert all(p.grad is None for p in model.actor.parameters())
    for block in model.estimator_modules():
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in block.parameters())
    export = HistoryActorCritic(342, 60, 16)
    export.encoder.load_state_dict(model.encoder.state_dict())
    export.actor.load_state_dict(model.actor.state_dict())
    torch.testing.assert_close(export(history), actions)


def test_ppo_defaults_single_gpu_load_and_param_list_allreduce(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import inspect
    import torch.distributed as dist

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    from loco_rl.algorithms.ppo import PPO
    from loco_rl.distributed import average_gradients
    from loco_rl.runners import OnPolicyRunner

    sig = inspect.signature(PPO.__init__)
    assert sig.parameters["clip_value_min"].default is None
    assert sig.parameters["clip_value_max"].default is None

    # Verify average_gradients accepts a parameter list as well as an nn.Module.
    seen = {}
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor: seen.setdefault("sum", tensor.clone()))
    layer = torch.nn.Linear(2, 1, bias=False)
    layer.weight.grad = torch.tensor([[2.0, 4.0]])
    average_gradients(list(layer.parameters()))
    torch.testing.assert_close(layer.weight.grad, torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(seen["sum"], torch.tensor([1.0, 2.0]))

    class RoughEnv:
        num_envs, num_actions, max_episode_length, step_dt, device = 4, 16, 4, 0.02, "cpu"
        cfg = SimpleNamespace()

        def __init__(self):
            self.unwrapped = self
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
            self.obs = torch.zeros(self.num_envs, 342)
            self.critic = torch.zeros(self.num_envs, 255)

        def get_observations(self):
            return self.obs, {"observations": {"critic": self.critic}}

        def step(self, actions):
            self.obs = torch.randn(self.num_envs, 342) * 0.1
            self.critic = torch.randn(self.num_envs, 255) * 0.1
            self.episode_length_buf += 1
            dones = self.episode_length_buf >= self.max_episode_length
            self.episode_length_buf[dones] = 0
            return self.obs, -actions.square().mean(-1), dones, {"observations": {"critic": self.critic}}

    def make_cfg(lr):
        return {
            "policy": {"class_name": "RoughActorCritic", "actor_hidden_dims": [32],
                       "critic_hidden_dims": [32], "activation": "elu", "init_noise_std": 0.5},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 2,
                          "learning_rate": lr},
            "num_steps_per_env": 4, "save_interval": 1, "empirical_normalization": False,
            "logger": "tensorboard",
        }

    runner = OnPolicyRunner(RoughEnv(), make_cfg(2.5e-4), log_dir=str(tmp_path), device="cpu")
    runner.learn(1)
    ckpt = tmp_path / "model_0.pt"
    assert ckpt.is_file()
    runner.writer.close()

    fresh_lr = OnPolicyRunner(RoughEnv(), make_cfg(5e-4), log_dir=None, device="cpu")
    fresh_lr.load(str(ckpt), load_optimizer=False)
    assert fresh_lr.current_learning_iteration == 1
    assert fresh_lr.alg.learning_rate == pytest.approx(5e-4)

    restored_lr = OnPolicyRunner(RoughEnv(), make_cfg(5e-4), log_dir=None, device="cpu")
    restored_lr.load(str(ckpt), load_optimizer=True)
    assert restored_lr.current_learning_iteration == 1
    assert restored_lr.alg.learning_rate == pytest.approx(runner.alg.learning_rate)
